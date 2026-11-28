"""Our one and only door to the LLM (Groq). Every agent calls `LLMClient.ask()`.

Why a wrapper instead of calling the model directly?  Groq's FREE tier is strict:
    * 8,000 tokens per minute PER MODEL - and a request is rejected up front if
      (prompt tokens + max output tokens) is over that number;
    * 200,000 tokens per day, 30 requests per minute.
So this wrapper:
    1. estimates tokens and shrinks `max_tokens` (or refuses) if a call cannot fit;
    2. waits (RateLimiter) until the per-minute token budget has room;
    3. retries politely when Groq answers "429 try again in 7.5s";
    4. can ask for JSON and repair it once if the model rambles;
    5. counts tokens so the UI can show what a run cost.
Planner / query-writing calls use a smaller "fast" model (separate per-minute budget);
the writer and critic use the big model.
"""
from __future__ import annotations

import json
import re
import time
from typing import Any, Callable, Optional

from jurismind import config
from jurismind.ratelimit import RateLimiter, RateLimitExceeded
from jurismind.textutil import estimate_tokens

MIN_OUTPUT_TOKENS = 400       # below this the model cannot give a useful answer
MAX_RATE_LIMIT_WAIT = 90.0    # seconds; a longer 429 wait usually means the DAILY limit is gone


class LLMError(RuntimeError):
    """The LLM call failed in a way retrying will not fix."""


class PromptTooLarge(LLMError):
    """prompt + requested output cannot fit in the per-minute token budget."""


# ---------------------------------------------------------------------------------
# helpers (pure functions - easy to test)
# ---------------------------------------------------------------------------------
def parse_retry_seconds(message: str) -> Optional[float]:
    """Groq errors contain e.g. 'Please try again in 6m50.832s' or '... in 7.5s' or '... in 120ms'."""
    match = re.search(r"try again in\s+([0-9a-z.\s]+)", message or "", flags=re.IGNORECASE)
    if not match:
        return None
    seconds, found = 0.0, False
    for number, unit in re.findall(r"(\d+(?:\.\d+)?)\s*(ms|m|s|h)(?![a-z])", match.group(1).lower()):
        found = True
        seconds += float(number) * {"ms": 0.001, "s": 1, "m": 60, "h": 3600}[unit]
    return seconds if found else None


def parse_json_object(text: str) -> Optional[dict]:
    """Pull a JSON object out of model output, tolerating code fences and extra chatter."""
    if not text:
        return None
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.IGNORECASE)
    for candidate in (cleaned, cleaned[cleaned.find("{"): cleaned.rfind("}") + 1]):
        try:
            data = json.loads(candidate)
            if isinstance(data, dict):
                return data
        except (ValueError, TypeError):
            continue
    return None


def _default_chat_factory(api_key: str) -> Callable[..., Any]:
    """Builds ChatGroq models. Imported lazily so tests (and the rest of the app) do not
    need langchain-groq installed just to import this file."""

    def factory(model: str, effort: str, max_tokens: int, temperature: float):
        from langchain_groq import ChatGroq

        base = dict(model=model, api_key=api_key, temperature=temperature,
                    max_tokens=max_tokens, max_retries=0, timeout=90)  # we do our own retries
        # `reasoning_effort` (low/medium/high) controls how many hidden "thinking" tokens
        # gpt-oss spends. Different langchain-groq versions accept it differently:
        try:
            return ChatGroq(reasoning_effort=effort, **base)
        except Exception:
            try:
                return ChatGroq(model_kwargs={"reasoning_effort": effort}, **base)
            except Exception:
                return ChatGroq(**base)

    return factory


# ---------------------------------------------------------------------------------
class LLMClient:
    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        fast_model: Optional[str] = None,
        tpm: Optional[int] = None,
        rpm: Optional[int] = None,
        chat_factory: Optional[Callable[..., Any]] = None,
        sleep: Callable[[float], None] = time.sleep,
        max_attempts: int = 4,
    ):
        self.api_key = api_key or config.GROQ_API_KEY
        self.model = model or config.GROQ_MODEL
        self.fast_model = fast_model or config.GROQ_FAST_MODEL or self.model
        self.tpm = tpm or config.GROQ_TPM
        self.rpm = rpm or config.GROQ_RPM
        if chat_factory is None and not self.api_key:
            raise LLMError("GROQ_API_KEY is not set (see .env.example).")
        self._chat_factory = chat_factory or _default_chat_factory(self.api_key)
        self._sleep = sleep
        self.max_attempts = max_attempts
        self._chats: dict[tuple, Any] = {}
        self._token_limiters: dict[str, RateLimiter] = {}
        self._request_limiters: dict[str, RateLimiter] = {}
        self.tokens_by_model: dict[str, int] = {}
        self.calls = 0

    # ---- statistics for the UI -------------------------------------------------
    @property
    def tokens_used(self) -> int:
        return sum(self.tokens_by_model.values())

    # ---- main entry points -----------------------------------------------------
    def ask(
        self,
        system: str,
        user: str,
        *,
        max_tokens: int = 800,
        effort: str = "low",
        temperature: float = 0.0,
        fast: bool = False,
        config: Optional[dict] = None,
        label: str = "llm",
    ) -> str:
        """Send one prompt, return the model's text answer.

        fast=True uses the smaller model. `config` is the LangGraph/LangChain run config
        (it carries the Langfuse tracing callback); `label` names the call in the trace.
        """
        model = self.fast_model if fast else self.model
        est_in = estimate_tokens(system) + estimate_tokens(user) + 20
        max_tokens = min(max_tokens, self.tpm - est_in)
        if max_tokens < MIN_OUTPUT_TOKENS:
            raise PromptTooLarge(
                f"Prompt is about {est_in} tokens; with the per-minute budget of {self.tpm} "
                "there is no room left for an answer. Reduce the evidence or the draft size."
            )
        messages = [("system", system), ("human", user)]
        run_config = {**(config or {}), "run_name": label}
        token_limiter = self._limiter(self._token_limiters, model, [(60, self.tpm)], 150.0)
        request_limiter = self._limiter(self._request_limiters, model, [(60, self.rpm)], 90.0)
        bumped = False

        for attempt in range(self.max_attempts):
            try:
                reservation = token_limiter.acquire(est_in + max_tokens)
                request_limiter.acquire(1)
            except RateLimitExceeded as exc:
                raise LLMError(f"Groq budget: {exc}") from exc

            chat = self._get_chat(model, effort, max_tokens, temperature)
            try:
                response = chat.invoke(messages, config=run_config)
            except Exception as exc:  # network error, 429, 413, ...
                token_limiter.settle(reservation, 0)
                text = str(exc)
                lowered = text.lower()
                if "413" in lowered or "request too large" in lowered:
                    raise PromptTooLarge(text[:300]) from exc
                if "429" in lowered or "rate limit" in lowered:
                    wait = parse_retry_seconds(text)
                    if wait is not None and wait > MAX_RATE_LIMIT_WAIT:
                        raise LLMError(
                            f"Groq rate limit reached (resets in about {wait / 60:.0f} min). "
                            "On the free tier this is usually the daily token limit."
                        ) from exc
                    self._sleep((wait if wait is not None else 5.0 * (attempt + 1)) + 0.5)
                    continue
                if attempt < self.max_attempts - 1:  # transient problem: short backoff
                    self._sleep(2.0 * (attempt + 1))
                    continue
                raise LLMError(f"LLM call failed: {text[:300]}") from exc

            answer = _message_text(response)
            used = _total_tokens(response) or (est_in + estimate_tokens(answer))
            token_limiter.settle(reservation, used)
            self.tokens_by_model[model] = self.tokens_by_model.get(model, 0) + used
            self.calls += 1

            if answer.strip():
                return answer.strip()
            # Empty answer. With reasoning models this usually means the token budget was used
            # up by hidden thinking. Try once with a bigger budget if the limit allows it.
            finish = (getattr(response, "response_metadata", None) or {}).get("finish_reason")
            bigger = min(int(max_tokens * 1.5), self.tpm - est_in)
            if finish == "length" and not bumped and bigger > max_tokens:
                max_tokens, bumped = bigger, True
                continue
            raise LLMError(
                "The model returned an empty answer (its token budget was probably used up by "
                "reasoning). Try again, or lower the amount of evidence."
            )
        raise LLMError("The LLM kept failing after several retries.")

    def ask_json(self, system: str, user: str, **kwargs) -> Optional[dict]:
        """Like ask(), but expects a JSON object. Retries once if the reply is not valid JSON.
        Returns None if it still is not - callers must have a fallback."""
        system_json = system + "\nReply with ONLY one JSON object. No code fences, no commentary."
        data = parse_json_object(self.ask(system_json, user, **kwargs))
        if data is not None:
            return data
        repair = user + "\n\nYour previous reply was not valid JSON. Reply again with ONLY the JSON object."
        return parse_json_object(self.ask(system_json, repair, **kwargs))

    # ---- internals -------------------------------------------------------------
    def _limiter(self, store: dict, model: str, windows, max_wait: float) -> RateLimiter:
        if model not in store:
            store[model] = RateLimiter(windows, name=f"Groq {model}", max_wait=max_wait,
                                       clock=time.monotonic, sleep=self._sleep)
        return store[model]

    def _get_chat(self, model: str, effort: str, max_tokens: int, temperature: float):
        key = (model, effort, max_tokens, temperature)
        if key not in self._chats:
            self._chats[key] = self._chat_factory(model, effort, max_tokens, temperature)
        return self._chats[key]


def _message_text(response: Any) -> str:
    content = getattr(response, "content", "")
    if isinstance(content, list):  # some models return a list of content blocks
        return "".join(part.get("text", "") if isinstance(part, dict) else str(part) for part in content)
    return content or ""


def _total_tokens(response: Any) -> Optional[int]:
    usage = getattr(response, "usage_metadata", None)
    if isinstance(usage, dict):
        return usage.get("total_tokens")
    return None
