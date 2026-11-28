"""The 'run it' layer used by the web app and the command-line script.

  build_dependencies()  -> creates the API clients (the toolbox)
  JurisMindPipeline.run -> runs the graph, streams progress lines, returns a plain dict
                           (JSON-friendly) that the UI can display and save.
"""
from __future__ import annotations

import time
import uuid
from dataclasses import asdict
from typing import Callable, Optional

from jurismind import config as settings
from jurismind.deps import Dependencies
from jurismind.llm import LLMClient
from jurismind.store import PassageStore, make_store
from jurismind.tools.courtlistener import CourtListenerClient
from jurismind.tools.tavily import StatuteSearch
from jurismind.tracing import Tracer, make_tracer


class StoreFactory:
    """Creates a fresh vector store for each researcher and remembers which backend was used."""

    def __init__(self, maker: Callable[[], PassageStore] = make_store):
        self._maker = maker
        self.stores: list[PassageStore] = []

    def __call__(self) -> PassageStore:
        store = self._maker()
        self.stores.append(store)
        return store

    def summary(self) -> str:
        if not self.stores:
            return "not used"
        backends = sorted({s.backend for s in self.stores})
        notes = sorted({s.backend_note for s in self.stores if s.backend_note})
        return "/".join(backends) + (f" ({notes[0]})" if notes else "")


def build_dependencies(groq_key: Optional[str] = None, courtlistener_token: Optional[str] = None,
                       tavily_key: Optional[str] = None) -> tuple[Dependencies, StoreFactory]:
    """Create the real API clients. Keys passed in (e.g. typed by a visitor) win over the
    environment; otherwise the .env / Streamlit-secrets values are used."""
    factory = StoreFactory()
    deps = Dependencies(
        llm=LLMClient(api_key=groq_key),
        courtlistener=CourtListenerClient(token=courtlistener_token),
        store_factory=factory,
        statutes=StatuteSearch(api_key=tavily_key),
    )
    return deps, factory


def estimate_courtlistener_calls(n_jurisdictions: int, depth: dict, max_revisions: int) -> tuple[int, int]:
    """(minimum, maximum) CourtListener calls a run may need, ignoring cache hits."""
    per_jurisdiction = depth["queries"] + depth["fulltext"]
    minimum = n_jurisdictions * per_jurisdiction
    return minimum + 1, minimum + 1 + max_revisions     # +1 verification pass, +1 per revision


def _default_graph_factory(deps: Dependencies):
    from jurismind.graph import build_graph   # imported lazily: needs langgraph
    return build_graph(deps)


class JurisMindPipeline:
    def __init__(self, deps: Dependencies, store_factory: Optional[StoreFactory] = None,
                 tracer: Optional[Tracer] = None, graph_factory: Callable = _default_graph_factory):
        self.deps = deps
        self.store_factory = store_factory
        self.tracer = tracer if tracer is not None else make_tracer()
        self._graph_factory = graph_factory

    def run(self, *, matter: str, jurisdictions: list[str], issues: str,
            depth_name: str = settings.DEFAULT_DEPTH, max_revisions: int = settings.MAX_REVISIONS,
            use_critic: bool = True, on_log: Optional[Callable[[str], None]] = None) -> dict:
        started = time.time()
        state0 = {
            "matter": matter, "jurisdictions": list(jurisdictions), "issues": issues,
            "max_revisions": max_revisions, "use_critic": use_critic,
            "depth": settings.RESEARCH_DEPTHS.get(depth_name, settings.RESEARCH_DEPTHS[settings.DEFAULT_DEPTH]),
            "revision_count": 0, "evidence": [], "log": [], "warnings": [],
        }
        graph = self._graph_factory(self.deps)
        config = {**self.tracer.run_config(uuid.uuid4().hex[:12]), "recursion_limit": 40}

        final_state = None
        for mode, chunk in graph.stream(state0, config=config, stream_mode=["updates", "values"]):
            if mode == "updates":                       # a node just finished: show its log lines
                for update in chunk.values():
                    if isinstance(update, dict) and on_log:
                        for line in update.get("log", []):
                            on_log(line)
            elif mode == "values":                      # full state after each step; the last one wins
                final_state = chunk
        if final_state is None:
            raise RuntimeError("The graph finished without producing a result.")

        result = make_result(final_state, self.deps, self.store_factory, time.time() - started)
        ok = sum(1 for c in result["citations"] if c["status"] == "verified" and not c["flags"])
        trace_url = self.tracer.finish({
            "critic_mean": result["critic_mean"],
            "citations_ok_ratio": ok / len(result["citations"]) if result["citations"] else 1.0,
            "revisions": result["revisions"],
        })
        result["trace_url"] = trace_url
        result["trace_note"] = "" if trace_url else self.tracer.error
        return result


def make_result(state: dict, deps: Dependencies, store_factory: Optional[StoreFactory], elapsed: float) -> dict:
    """Flatten the final graph state into a JSON-friendly dict for the UI."""
    llm, cl = deps.llm, deps.courtlistener
    return {
        "status": state.get("status", "needs_review"),
        "memo_md": state.get("final_memo", ""),
        "warnings": list(dict.fromkeys(state.get("warnings", []))),
        "citations": [asdict(c) for c in state.get("citations", [])],
        "sources": [asdict(s) for s in state.get("sources", [])],
        "audit": state.get("audit_trail", []),
        "log": state.get("log", []),
        "scores": state.get("critic_scores", {}),
        "critic_mean": state.get("critic_mean", 0.0),
        "revisions": state.get("revision_count", 0),
        "tokens": getattr(llm, "tokens_used", 0),
        "llm_calls": getattr(llm, "calls", 0),
        "cl_calls": getattr(cl, "network_calls", 0),
        "cl_cache_hits": getattr(cl, "cache_hits", 0),
        "elapsed_s": round(elapsed, 1),
        "vector_backend": store_factory.summary() if store_factory else "",
        "jurisdictions": state.get("jurisdictions", []),
        "matter": state.get("matter", ""),
        "trace_url": None,
        "trace_note": "",
    }
