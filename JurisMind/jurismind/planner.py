"""PLANNER (the supervisor agent).

Reads the lawyer's request and decides WHAT to research. It returns one ResearchTask per
jurisdiction; the graph then starts one researcher agent per task, all running in parallel.

The planner uses the small, fast model. If the model's answer is unusable (bad JSON, API
hiccup) we fall back to a sensible default plan, so a flaky LLM never stops the pipeline.
"""
from __future__ import annotations

from typing import Optional

from jurismind.llm import LLMError
from jurismind.relevance import clean_terms
from jurismind.state import JurisMindState, ResearchTask
from jurismind.textutil import shorten

PLANNER_SYSTEM = """You are the supervising attorney on a legal due-diligence matter. Plan the research.
Reply with ONLY a JSON object:
{"sub_issues": ["up to 3 short, specific legal questions"],
 "topic_terms": ["5 to 8 words or phrases, including synonyms and spelling variants, that ANY relevant court passage on this topic would contain, e.g. non-compete, noncompetition, covenant not to compete, restraint of trade"],
 "tasks": [{"jurisdiction": "<one allowed jurisdiction>", "focus": "<one sentence: the key statute, doctrine or test to research in that jurisdiction>"}]}
Rules: exactly one task per allowed jurisdiction; do not add other jurisdictions; keep every string under 25 words."""


def match_jurisdiction(name: str, allowed: list[str]) -> Optional[str]:
    """Map whatever the LLM wrote ('new york', 'NY state') onto one of the allowed names."""
    low = name.strip().lower()
    if len(low) < 2:
        return None
    for a in allowed:
        if a.lower() == low:
            return a
    for a in allowed:
        if a.lower() in low or low in a.lower():
            return a
    return None


def parse_plan(data: Optional[dict], jurisdictions: list[str], issues_text: str) -> tuple[list[str], list[ResearchTask]]:
    """Turn the LLM's JSON (which may be missing or messy) into a safe plan.
    Guarantee: exactly one task per requested jurisdiction, in the requested order."""
    sub_issues: list[str] = []
    focus_by: dict[str, str] = {}
    topic_terms: list[str] = []
    if isinstance(data, dict):
        topic_terms = clean_terms(data.get("topic_terms"))
        raw = data.get("sub_issues")
        if isinstance(raw, list):
            sub_issues = [shorten(str(x), 160) for x in raw if str(x).strip()][:3]
        raw_tasks = data.get("tasks")
        if isinstance(raw_tasks, list):
            for item in raw_tasks:
                if not isinstance(item, dict):
                    continue
                j = match_jurisdiction(str(item.get("jurisdiction", "")), jurisdictions)
                if j and j not in focus_by:
                    focus_by[j] = shorten(str(item.get("focus", "")), 200)
    if not sub_issues:
        sub_issues = [shorten(issues_text, 160)]
    tasks = [ResearchTask(jurisdiction=j, issues=list(sub_issues), focus=focus_by.get(j, ""),
                          anchors=list(topic_terms))
             for j in jurisdictions]
    return sub_issues, tasks


def make_planner_node(llm):
    def planner_node(state: JurisMindState) -> dict:
        jurisdictions = state["jurisdictions"]
        user = (
            f"Matter: {shorten(state.get('matter', ''), 600)}\n"
            f"Issues to analyse: {shorten(state.get('issues', ''), 500)}\n"
            f"Allowed jurisdictions: {', '.join(jurisdictions)}"
        )
        note = ""
        try:
            data = llm.ask_json(PLANNER_SYSTEM, user, max_tokens=700, effort="low", fast=True, label="planner")
        except LLMError as exc:
            data, note = None, f" (planner model unavailable: {str(exc)[:80]}; used a default plan)"
        sub_issues, tasks = parse_plan(data, jurisdictions, state.get("issues", ""))
        log = [f"Planner: {len(tasks)} research task(s) - " + ", ".join(t.jurisdiction for t in tasks) + note]
        log += [f"  sub-issue: {s}" for s in sub_issues]
        terms = tasks[0].anchors if tasks else []
        log.append("  topic terms (relevance gate): " + (", ".join(terms) if terms else "none - gate OFF"))
        return {"sub_issues": sub_issues, "tasks": tasks, "log": log}

    return planner_node
