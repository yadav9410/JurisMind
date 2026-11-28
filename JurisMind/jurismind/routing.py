"""The DECISIONS of the graph, as plain functions (no LangGraph needed to read or test them).

graph.py connects these to the nodes. Each function looks at the shared state and returns
the NAME of the next step.
"""
from jurismind import config as settings


def fan_out_payloads(state: dict) -> list[dict]:
    """One payload per task -> one parallel researcher per jurisdiction."""
    depth = state.get("depth") or settings.RESEARCH_DEPTHS[settings.DEFAULT_DEPTH]
    return [{"task": t, "matter": state.get("matter", ""), "depth": depth} for t in state.get("tasks", [])]


def _can_revise(state: dict) -> bool:
    return state.get("revision_count", 0) < state.get("max_revisions", settings.MAX_REVISIONS)


def route_after_collect(state: dict) -> str:
    """No evidence at all? Do not let the writer guess - go straight to the final report."""
    return "writer" if state.get("sources") else "finalize"


def route_after_verifier(state: dict) -> str:
    if state.get("verification_unavailable"):      # API limit etc.: a rewrite cannot fix that
        return "finalize"
    if state.get("verification_passed"):
        return "critic" if state.get("use_critic", True) else "finalize"
    return "writer" if _can_revise(state) else "finalize"


def route_after_critic(state: dict) -> str:
    if state.get("critic_passed"):
        return "finalize"
    return "writer" if _can_revise(state) else "finalize"
