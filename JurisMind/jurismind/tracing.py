"""Langfuse tracing (OPTIONAL - the app works fine without it).

What it gives you: a web page for every run showing each agent step, each LLM call (prompt,
answer, tokens, latency) and scores such as "critic mean" - so a reviewer can see exactly
which source produced which claim. That is the "observability" requirement of the project.

How it works: LangGraph/LangChain support "callbacks". We hand ONE Langfuse callback to the
graph run and every node + LLM call inside it is recorded automatically (this needs
Python 3.11+ so the callback can follow the code into worker threads).

Tracing must NEVER break a run, so every Langfuse call here is wrapped in try/except.
"""
from __future__ import annotations

import os
from typing import Optional

from jurismind import config


class Tracer:
    def __init__(self, handler=None, client=None, error: str = ""):
        self.handler = handler
        self.client = client
        self.error = error              # why tracing is off / what went wrong (shown in the UI)
        self.trace_url: Optional[str] = None

    @property
    def enabled(self) -> bool:
        return self.handler is not None

    def run_config(self, session_id: str = "") -> dict:
        """Extra LangGraph run configuration that switches tracing on."""
        if not self.enabled:
            return {}
        metadata = {"langfuse_tags": ["jurismind"]}
        if session_id:
            metadata["langfuse_session_id"] = session_id
        return {"callbacks": [self.handler], "metadata": metadata}

    def finish(self, scores: Optional[dict] = None) -> Optional[str]:
        """Attach scores to the trace, flush it to Langfuse, and return the trace URL."""
        if not self.enabled:
            return None
        try:
            trace_id = getattr(self.handler, "last_trace_id", None)
            for name, value in (scores or {}).items():
                try:
                    self.client.create_score(trace_id=trace_id, name=name, value=float(value), data_type="NUMERIC")
                except Exception:
                    pass  # a missing score is not worth failing for
            self.client.flush()
            if trace_id:
                self.trace_url = self.client.get_trace_url(trace_id=trace_id)
        except Exception as exc:
            self.error = f"Langfuse error: {type(exc).__name__}: {str(exc)[:120]}"
        return self.trace_url


def make_tracer(enabled: bool = True) -> Tracer:
    """Create a Tracer if Langfuse keys are configured; otherwise a disabled one."""
    if not enabled:
        return Tracer(error="Tracing switched off.")
    public_key = config.LANGFUSE_PUBLIC_KEY
    secret_key = config.LANGFUSE_SECRET_KEY
    if not (public_key and secret_key):
        return Tracer(error="Langfuse keys not set (LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY).")

    # Langfuse's SDK reads environment variables internally. Populate them from
    # Streamlit secrets (or the local environment) without exposing them in the UI.
    os.environ["LANGFUSE_PUBLIC_KEY"] = public_key
    os.environ["LANGFUSE_SECRET_KEY"] = secret_key
    base_url = config.LANGFUSE_BASE_URL or config.LANGFUSE_HOST or "https://cloud.langfuse.com"
    if base_url:
        os.environ["LANGFUSE_BASE_URL"] = base_url
        os.environ.setdefault("LANGFUSE_HOST", base_url)
    try:
        from langfuse import get_client
        from langfuse.langchain import CallbackHandler

        return Tracer(handler=CallbackHandler(), client=get_client())
    except Exception as exc:
        return Tracer(error=f"Langfuse unavailable: {type(exc).__name__}: {str(exc)[:120]}")
