"""A small, thread-safe rate limiter used for BOTH of our scarce resources:

  * CourtListener API calls   (default: 5 per minute, 50 per hour, 125 per day)
  * Groq tokens               (free tier: 8,000 per minute per model)

How it works (a "sliding window"): we remember when each past call happened and how
"big" it was. Before a new call we add up what happened inside each window. If the new
call would go over a limit, we sleep until enough old calls have expired, or - if the
wait would be very long (e.g. the hourly limit) - we raise an error with a clear message.
"""
from __future__ import annotations

import hashlib
import json
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from jurismind import config


class RateLimitExceeded(RuntimeError):
    """Raised when we would have to wait longer than `max_wait` seconds."""

    def __init__(self, message: str, wait_seconds: float):
        super().__init__(message)
        self.wait_seconds = wait_seconds


@dataclass
class _Event:
    time: float
    amount: float


class RateLimiter:
    def __init__(
        self,
        windows: list[tuple[float, float]],
        *,
        name: str = "API",
        clock: Callable[[], float] = time.time,
        sleep: Callable[[float], None] = time.sleep,
        max_wait: float = 90.0,
        state_file: Optional[Path] = None,
    ):
        """windows: list of (window_seconds, limit), e.g. [(60, 5), (3600, 50), (86400, 125)].
        An empty list means "no limits" (handy in tests)."""
        self.windows = list(windows)
        self.name = name
        self._clock = clock
        self._sleep = sleep
        self.max_wait = max_wait
        self.state_file = state_file
        self._events: list[_Event] = []
        self._lock = threading.Lock()
        self._load()

    # ---- public API ------------------------------------------------------------
    def acquire(self, amount: float = 1.0) -> _Event:
        """Reserve `amount` units (1 call, or N tokens). Blocks until allowed."""
        waited = 0.0
        while True:
            with self._lock:
                now = self._clock()
                self._purge(now)
                wait = self._wait_needed(now, amount)
                if wait <= 0:
                    event = _Event(now, amount)
                    self._events.append(event)
                    self._save()
                    return event
            if waited + wait > self.max_wait:
                raise RateLimitExceeded(
                    f"{self.name} limit reached: you would need to wait about {wait / 60:.0f} min "
                    f"({wait:.0f}s).",
                    wait,
                )
            self._sleep(wait)
            waited += wait

    def settle(self, event: _Event, actual: float) -> None:
        """After a call finishes, replace our estimate with the real amount (e.g. real tokens)."""
        with self._lock:
            event.amount = actual
            self._save()

    def usage(self) -> list[dict]:
        """Current usage per window - used by the UI to show 'x of y calls used'."""
        with self._lock:
            now = self._clock()
            self._purge(now)
            return [
                {"window": seconds, "limit": limit, "used": self._used(now, seconds)}
                for seconds, limit in self.windows
            ]

    # ---- internals -------------------------------------------------------------
    def _used(self, now: float, seconds: float) -> float:
        return sum(e.amount for e in self._events if e.time > now - seconds)

    def _purge(self, now: float) -> None:
        if not self.windows:
            self._events.clear()
            return
        longest = max(s for s, _ in self.windows)
        self._events = [e for e in self._events if e.time > now - longest]

    def _wait_needed(self, now: float, amount: float) -> float:
        worst = 0.0
        for seconds, limit in self.windows:
            inside = sorted((e for e in self._events if e.time > now - seconds), key=lambda e: e.time)
            used = sum(e.amount for e in inside)
            if used + amount <= limit or not inside:
                continue  # fits (or the call alone is bigger than the limit: let it through)
            need = used + amount - limit
            freed, wait_until = 0.0, now
            for e in inside:  # oldest first: when have enough old calls expired?
                freed += e.amount
                wait_until = e.time + seconds
                if freed >= need:
                    break
            worst = max(worst, wait_until - now + 0.05)
        return worst

    def _load(self) -> None:
        if not self.state_file or not Path(self.state_file).exists() or not self.windows:
            return
        try:
            raw = json.loads(Path(self.state_file).read_text(encoding="utf-8"))
            now = self._clock()
            longest = max(s for s, _ in self.windows)
            self._events = [_Event(t, a) for t, a in raw if t > now - longest]
        except (OSError, ValueError, TypeError):
            self._events = []  # a corrupt usage file must never crash the app

    def _save(self) -> None:
        if not self.state_file:
            return
        try:
            path = Path(self.state_file)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps([[e.time, e.amount] for e in self._events]), encoding="utf-8")
        except OSError:
            pass


def make_courtlistener_limiter(token: Optional[str] = None) -> RateLimiter:
    """Limiter for CourtListener. Usage is saved to disk (per token) so that limits are
    respected even if you stop and restart the app."""
    token = token or config.COURTLISTENER_TOKEN
    tag = hashlib.sha256(token.encode()).hexdigest()[:8] if token else "anon"
    return RateLimiter(
        [(60, config.CL_PER_MINUTE), (3600, config.CL_PER_HOUR), (86400, config.CL_PER_DAY)],
        name="CourtListener",
        max_wait=75,  # sleep through per-minute waits, but raise for hourly/daily limits
        state_file=config.CACHE_ROOT / f"courtlistener_usage_{tag}.json",
    )
