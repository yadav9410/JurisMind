"""CourtListener API wrapper: opinion search, full-text download, citation lookup.

Design notes (read these first!)
- CourtListener's free limits are tiny (5 calls/minute, 50/hour, 125/day), so:
    * every response is cached on disk - repeating a request is FREE;
    * every non-cached call goes through a RateLimiter that sleeps (per-minute limit) or
      raises CourtListenerBudgetError (hourly/daily limit) instead of getting us blocked.
- Endpoint paths and response fields come from the v4 API docs. Parsing is defensive
  (.get everywhere) so a missing field never crashes the pipeline.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Optional

import requests

from jurismind import config
from jurismind.ratelimit import RateLimiter, RateLimitExceeded, make_courtlistener_limiter
from jurismind.state import Citation, Evidence
from jurismind.textutil import strip_html


class CourtListenerError(RuntimeError):
    """Anything that went wrong talking to CourtListener."""


class CourtListenerBudgetError(CourtListenerError):
    """We hit (or would hit) a rate limit. Retrying immediately will not help."""


class CourtListenerClient:
    def __init__(
        self,
        token: Optional[str] = None,
        cache_dir: Optional[Path] = None,
        use_cache: bool = True,
        limiter: Optional[RateLimiter] = None,
        session: Optional[requests.Session] = None,
    ):
        self.token = token or config.COURTLISTENER_TOKEN
        if not self.token:
            raise CourtListenerError("COURTLISTENER_TOKEN is not set (see .env.example).")
        self.cache_dir = Path(cache_dir or config.CACHE_DIR)
        self.use_cache = use_cache
        # limiter=None -> real limits from config; pass RateLimiter([]) for "no limits" in tests
        self.limiter = limiter if limiter is not None else make_courtlistener_limiter(self.token)
        self.session = session or requests.Session()
        self.network_calls = 0   # calls that really hit the API (cache hits do not count)
        self.cache_hits = 0
        if self.use_cache:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    # ---- low-level -------------------------------------------------------------
    def _cache_path(self, method: str, path: str, params: dict | None, data: dict | None) -> Path:
        blob = json.dumps([method, path, params, data], sort_keys=True)
        return self.cache_dir / f"{hashlib.sha256(blob.encode()).hexdigest()}.json"

    def _request(self, method: str, path: str, params: dict | None = None, data: dict | None = None):
        cache_file = self._cache_path(method, path, params, data)
        if self.use_cache and cache_file.exists():
            try:
                payload = json.loads(cache_file.read_text(encoding="utf-8"))
                self.cache_hits += 1
                return payload
            except (OSError, ValueError):
                pass  # unreadable cache file: just fetch again

        url = f"{config.COURTLISTENER_BASE_URL}{path}"
        headers = {"Authorization": f"Token {self.token}"}  # "Token", not "Bearer"

        for attempt in range(2):
            try:
                self.limiter.acquire()
            except RateLimitExceeded as exc:
                raise CourtListenerBudgetError(str(exc)) from exc
            self.network_calls += 1
            resp = self.session.request(method, url, params=params, data=data, headers=headers, timeout=30)
            if resp.status_code == 429:
                retry_after = _retry_after_seconds(resp)
                if attempt == 0 and retry_after is not None and retry_after <= 30:
                    time.sleep(retry_after + 1)  # short throttle: wait and try once more
                    continue
                raise CourtListenerBudgetError(
                    "CourtListener says we are rate-limited"
                    + (f" (try again in about {retry_after / 60:.0f} min)." if retry_after else ".")
                    + " Check your usage on your CourtListener profile page."
                )
            break

        if resp.status_code == 401:
            raise CourtListenerError("401 from CourtListener: check COURTLISTENER_TOKEN (header must be 'Token ...').")
        if not resp.ok:
            raise CourtListenerError(f"CourtListener {resp.status_code}: {resp.text[:200]}")

        payload = resp.json()
        if self.use_cache:
            try:
                cache_file.write_text(json.dumps(payload), encoding="utf-8")
            except OSError:
                pass
        return payload

    # ---- search ----------------------------------------------------------------
    def search_opinions(
        self,
        query: str,
        jurisdiction: str,
        courts: Optional[list[str]] = None,
        max_results: int = 5,
        filed_after: Optional[str] = None,
    ) -> list[Evidence]:
        """Search case-law opinions. Returns one Evidence per case (text = the search snippet)."""
        courts = courts or config.JURISDICTION_COURTS.get(jurisdiction, [])
        params: dict = {"q": query, "type": "o", "order_by": "score desc"}
        if config.CL_HIGHLIGHT:
            params["highlight"] = config.CL_HIGHLIGHT
        if courts:
            params["court"] = " ".join(courts)
        if filed_after:
            params["filed_after"] = filed_after

        try:
            payload = self._request("GET", "/search/", params=params)
        except CourtListenerError as exc:
            # `highlight` is an optional extra. If the API rejects it (HTTP 400), retry once without it.
            if "highlight" in params and str(exc).startswith("CourtListener 400"):
                params.pop("highlight")
                payload = self._request("GET", "/search/", params=params)
            else:
                raise
        evidence: list[Evidence] = []
        for item in (payload.get("results") or [])[:max_results]:
            opinions = item.get("opinions") or []
            snippets = [strip_html(o.get("snippet", "")) for o in opinions]
            text = " ... ".join(s for s in snippets if s)
            cites = item.get("citation") or []
            evidence.append(
                Evidence(
                    evidence_id=f"cl-{item.get('cluster_id')}",
                    jurisdiction=jurisdiction,
                    source_type="case",
                    title=strip_html(item.get("caseName") or item.get("case_name") or "") or "Unknown case",
                    url=config.COURTLISTENER_SITE_URL + (item.get("absolute_url") or ""),
                    text=text,
                    citation=strip_html(cites[0]) if cites else None,
                    date_filed=item.get("dateFiled"),
                    court=strip_html(item.get("court") or "") or None,
                    opinion_id=(opinions[0].get("id") if opinions else None),
                )
            )
        return evidence

    def get_opinion_text(self, opinion_id: int, max_chars: int = 8000) -> str:
        """Download one opinion's full text (trimmed). Costs one API call unless cached."""
        payload = self._request("GET", f"/opinions/{opinion_id}/")
        raw = payload.get("plain_text") or strip_html(
            payload.get("html_with_citations") or payload.get("html") or ""
        )
        return (raw or "")[:max_chars]

    # ---- citation verification -------------------------------------------------
    def lookup_citations(self, text: str) -> list[Citation]:
        """Check EVERY citation found in `text` with ONE request.

        Status codes (CourtListener docs): 200 found, 300 ambiguous (several cases match),
        400 invalid reporter/format, 404 not found, 429 too many citations in one request.
        """
        payload = self._request("POST", "/citation-lookup/", data={"text": text})
        results: list[Citation] = []
        for item in payload if isinstance(payload, list) else []:
            status_code = item.get("status")
            clusters = item.get("clusters") or []
            first = clusters[0] if clusters else {}
            url = first.get("absolute_url")
            c = Citation(
                raw=item.get("citation", ""),
                matched_url=(config.COURTLISTENER_SITE_URL + url) if url else None,
                matched_case_name=first.get("case_name"),
                detail=item.get("error_message") or None,
            )
            if status_code == 200:
                c.status = "verified"
            elif status_code == 300:
                c.status = "ambiguous"
            elif status_code == 404:
                c.status = "not_found"
            elif status_code == 400:
                c.status = "invalid"
            else:  # 429 or anything unexpected: NEVER treat as verified
                c.status = "unchecked"
                c.detail = c.detail or f"unexpected status {status_code}"
            results.append(c)
        return results


def _retry_after_seconds(resp) -> Optional[float]:
    try:
        return float(resp.headers.get("Retry-After"))
    except (TypeError, ValueError):
        return None
