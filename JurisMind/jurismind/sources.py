"""Turning retrieved passages into the numbered SOURCES block the writer sees.

Free-tier LLM calls have a hard token ceiling, so `fit_to_budget` trims the evidence
(first by shortening passages, then by dropping the lowest-ranked ones) until it fits.
Labels (E1, E2, ...) are assigned AFTER trimming, so the labels the verifier checks are
exactly the ones the writer was shown.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Optional

from jurismind import config
from jurismind.state import Evidence
from jurismind.textutil import estimate_tokens, shorten


def short_court(court: Optional[str]) -> str:
    return court or "court unknown"


def format_source(e: Evidence, max_chars: Optional[int] = None) -> str:
    """One compact block, e.g.
    [E2] Ixchel Pharma, LLC v. Biogen, Inc., 9 Cal. 5th 1130 (2020) | California Supreme Court | case
    "passage text..."
    """
    year = (e.date_filed or "")[:4]
    cite = e.citation if e.citation else "no reporter citation"
    head = f"[{e.label or 'E?'}] {e.title}, {cite}" + (f" ({year})" if year else "")
    kind = "statute" if e.source_type == "statute" else "case"
    body = shorten(e.text, max_chars) if max_chars else e.text
    return f"{head} | {short_court(e.court)} | {kind}\n\"{body}\""


def format_sources(sources: list[Evidence]) -> str:
    return "\n\n".join(format_source(s) for s in sources)


def fit_to_budget(groups: dict[str, list[Evidence]], budget_tokens: int) -> dict[str, list[Evidence]]:
    """Trim {jurisdiction: [passages]} so the formatted sources fit in `budget_tokens`.

    Step 1: shorten every passage a little at a time (down to 300 characters).
    Step 2: if still too big, drop the last passage of the jurisdiction that has the most
            (never dropping a jurisdiction's only passage)."""
    work = {j: list(items) for j, items in groups.items()}
    limit = config.PASSAGE_CHARS

    def size() -> int:
        flat = [replace(e, text=shorten(e.text, limit)) for items in work.values() for e in items]
        return estimate_tokens(format_sources(flat))

    while size() > budget_tokens and limit > 300:
        limit = int(limit * 0.85)
    while size() > budget_tokens:
        biggest = max(work, key=lambda j: len(work[j]))
        if len(work[biggest]) <= 1:
            break  # cannot drop more without losing a whole jurisdiction
        work[biggest].pop()
    return {j: [replace(e, text=shorten(e.text, limit)) for e in items] for j, items in work.items()}


def collect_node(state) -> dict:
    """FAN-IN step: runs once, after ALL parallel researchers finished.

    Merges their passages, removes exact duplicates, trims everything to the token budget,
    and hands out the labels E1, E2, ... that the writer will cite and the verifier will check.
    """
    order = [t.jurisdiction for t in state.get("tasks", [])] or list(state.get("jurisdictions", []))
    groups: dict[str, list[Evidence]] = {j: [] for j in order}
    seen: set[tuple] = set()
    for e in state.get("evidence", []):
        key = (e.evidence_id, e.text[:60])
        if key in seen:
            continue
        seen.add(key)
        groups.setdefault(e.jurisdiction, []).append(e)
    for items in groups.values():      # statutes first -> they are the last to be trimmed away
        items.sort(key=lambda e: e.source_type != "statute")

    trimmed = fit_to_budget(groups, config.SOURCES_TOKEN_BUDGET)
    sources: list[Evidence] = []
    for j in groups:
        for e in trimmed[j]:
            sources.append(replace(e, label=f"E{len(sources) + 1}"))
    empty = [j for j in groups if not trimmed[j]]
    statute_only = [j for j in groups if trimmed[j] and not any(e.source_type == "case" for e in trimmed[j])]
    summary = ", ".join(f"{j}: {len(trimmed[j])}" for j in groups)
    return {
        "sources": sources,
        "log": [f"Collect: {len(sources)} labelled source passage(s) ({summary})"],
        "warnings": [f"No authority could be retrieved for {j}, so the memo cannot analyse it." for j in empty]
                    + [f"Only statutory text (no case law) was retrieved for {j}." for j in statute_only],
    }
