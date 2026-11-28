"""RESEARCHER agents - one per jurisdiction, running in parallel.

What one researcher does (for one jurisdiction, e.g. California):
  1. Ask the fast LLM for 1-2 targeted CourtListener search queries (legal terms of art,
     quoted phrases, statute numbers - CourtListener is a KEYWORD search engine).
  2. Run the searches, merge duplicates, keep the best few cases.
  3. Download the full text of the top case(s), chop it into chunks, store the chunks in
     the vector store, and pull out the chunks most relevant to the legal question.
  4. For the other cases, use the search snippet as the evidence passage.
  5. (Optional) ask Tavily for the statute text from official legal websites.
It returns Evidence passages. Every API call is limited (see ratelimit.py) so depth is
deliberately small. Nothing here ever invents text - passages are copied from sources.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, replace
from typing import Optional

from jurismind import config as settings
from jurismind.deps import Dependencies
from jurismind.llm import LLMError
from jurismind.state import Evidence, ResearchTask
from jurismind.store import Chunk, split_text
from jurismind.textutil import shorten
from jurismind.tools.courtlistener import CourtListenerBudgetError, CourtListenerError

MIN_SNIPPET_CHARS = 120   # a search snippet shorter than this is not useful evidence

QUERY_SYSTEM = """You help a lawyer search CourtListener, a KEYWORD search engine for US court opinions.
Write search queries that will find opinions relevant to the research task.
Rules:
- 2 to 6 words per query. Use quoted phrases and statute section numbers, e.g. "section 16600" "restraint of trade".
- Use the legal terms of art courts actually write. Never write full sentences.
- case_queries: the requested number of DIFFERENT queries (different angles).
- statute_query: one short web-search query naming the governing statute or code section.
Reply with ONLY JSON: {"case_queries": ["..."], "statute_query": "..."}"""

_STOP = set("the and for with that this are from have has not under into such may any all can will "
            "whether between about their which when where should would could".split())


def _clean_queries(raw) -> list[str]:
    if not isinstance(raw, list):
        return []
    out = []
    for q in raw:
        q = str(q).strip()
        if 2 <= len(q) <= 120 and q not in out:
            out.append(q)
    return out


def fallback_queries(task: ResearchTask, n: int) -> list[str]:
    """Plain keyword queries built from the issue text - used only if the LLM fails."""
    text = " ".join(task.issues) + " " + task.focus
    words = list(dict.fromkeys(w.lower() for w in re.findall(r"[A-Za-z][A-Za-z-]{3,}", text)
                               if w.lower() not in _STOP))
    candidates = [" ".join(words[:4]), " ".join(words[3:7])]
    return [q for q in candidates if q][:n] or ["enforceability contract"]


def generate_queries(llm, task: ResearchTask, matter: str, n_queries: int) -> tuple[list[str], str, bool]:
    """Returns (case queries, statute query, used_fallback)."""
    user = (
        f"Jurisdiction: {task.jurisdiction}\nFocus: {task.focus or '(none given)'}\n"
        f"Sub-issues: {'; '.join(task.issues)}\nMatter: {shorten(matter, 300)}\n"
        f"Number of case_queries: {n_queries}"
    )
    try:
        data = llm.ask_json(QUERY_SYSTEM, user, max_tokens=700, effort="low", fast=True,
                            label=f"queries-{task.jurisdiction}")
    except LLMError:
        data = None
    queries = _clean_queries((data or {}).get("case_queries"))[:n_queries]
    statute_query = str((data or {}).get("statute_query") or "").strip()[:150]
    if not queries:
        return fallback_queries(task, n_queries), statute_query, True
    return queries, statute_query, False


# ---------------------------------------------------------------------------------
# merging and ranking search results
# ---------------------------------------------------------------------------------
@dataclass
class _Hit:
    best: Evidence
    count: int = 1       # in how many different queries did this case appear?
    first_rank: int = 0  # best position in any result list


def _title_key(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", title.lower())


def merge_hits(hits: dict[str, _Hit], results: list[Evidence]) -> None:
    """Combine results of several queries. The same case can appear twice (two queries, or
    two court records with the same title): we keep one and prefer the one with a citation."""
    for rank, ev in enumerate(results):
        key = _title_key(ev.title)
        if key in hits:
            h = hits[key]
            h.count += 1
            h.first_rank = min(h.first_rank, rank)
            if h.best.citation is None and ev.citation:
                h.best = ev
        else:
            hits[key] = _Hit(best=ev, count=1, first_rank=rank)


def rank_cases(hits: dict[str, _Hit]) -> list[Evidence]:
    """Most queries first, then best search rank, then prefer cases with a reporter citation."""
    ordered = sorted(hits.values(), key=lambda h: (-h.count, h.first_rank, h.best.citation is None))
    return [h.best for h in ordered]


def interleave(per_case: list[list[Evidence]], cap: int) -> list[Evidence]:
    """Take 1st passage of every case, then 2nd passages, ... so one case cannot hog the budget."""
    out: list[Evidence] = []
    for i in range(max((len(p) for p in per_case), default=0)):
        for passages in per_case:
            if i < len(passages) and len(out) < cap:
                out.append(passages[i])
    return out


# ---------------------------------------------------------------------------------
# the researcher itself
# ---------------------------------------------------------------------------------
def research_jurisdiction(task: ResearchTask, matter: str, depth: dict, deps: Dependencies):
    """Returns (evidence passages, log lines, warnings). Never raises for API-limit problems."""
    j = task.jurisdiction
    log: list[str] = []
    warnings: list[str] = []
    blocked = False

    # 1. queries ---------------------------------------------------------------------
    queries, statute_query, used_fallback = generate_queries(deps.llm, task, matter, depth["queries"])
    log.append(f"{j}: searching CourtListener with {len(queries)} quer{'y' if len(queries) == 1 else 'ies'}"
               + (" (fallback keywords)" if used_fallback else "") + ": " + " | ".join(queries))

    # 2. search + merge ----------------------------------------------------------------
    hits: dict[str, _Hit] = {}
    for q in queries:
        try:
            merge_hits(hits, deps.courtlistener.search_opinions(q, j, max_results=settings.MAX_CASES_PER_JURISDICTION + 1))
        except CourtListenerBudgetError as exc:
            blocked = True
            log.append(f"{j}: CourtListener limit reached ({exc})")
            break
        except CourtListenerError as exc:
            log.append(f"{j}: search failed for '{q}' ({str(exc)[:100]})")
    cases = rank_cases(hits)[: settings.MAX_CASES_PER_JURISDICTION]

    # 3. full text for the top case(s) -> vector store -> best chunks -----------------------
    store = deps.store_factory()
    query_text = f"{task.focus} {' '.join(task.issues)}".strip()
    per_case: list[list[Evidence]] = []
    fulltext_tries = 0
    for ev in cases:
        passages: list[Evidence] = []
        if fulltext_tries < depth["fulltext"] and ev.opinion_id and not blocked:
            fulltext_tries += 1
            try:
                full = deps.courtlistener.get_opinion_text(ev.opinion_id, max_chars=settings.OPINION_MAX_CHARS)
            except CourtListenerBudgetError as exc:
                blocked, full = True, ""
                log.append(f"{j}: CourtListener limit reached while downloading an opinion ({exc})")
            except CourtListenerError as exc:
                full = ""
                log.append(f"{j}: could not download '{ev.title}' ({str(exc)[:100]})")
            if full:
                store.add([Chunk(t, {"evidence_id": ev.evidence_id}) for t in split_text(full, settings.CHUNK_CHARS)])
                best = store.query(query_text or ev.title, k=2, where={"evidence_id": ev.evidence_id})
                passages = [replace(ev, text=shorten(c.text, settings.PASSAGE_CHARS)) for c in best]
        if not passages and len(ev.text) >= MIN_SNIPPET_CHARS:   # fall back to the search snippet
            passages = [replace(ev, text=shorten(ev.text, settings.PASSAGE_CHARS))]
        per_case.append(passages)
    backend = store.backend
    store.close()
    evidence = interleave(per_case, settings.PASSAGES_PER_JURISDICTION)

    # 4. statutes (optional) -----------------------------------------------------------
    statutes_found = 0
    if deps.statutes is not None and getattr(deps.statutes, "enabled", False) and statute_query:
        try:
            found = deps.statutes.search(statute_query, j, max_results=1)
            evidence = list(found) + evidence      # statutes first: they are dropped last when trimming
            statutes_found = len(found)
        except Exception as exc:  # Tavily problems must never stop the run
            log.append(f"{j}: statute search failed ({type(exc).__name__}); continuing with case law only")

    log.append(f"{j}: {len(cases)} case(s) found, {fulltext_tries} full text(s) read, "
               f"{len(evidence)} passage(s) kept ({statutes_found} statute); vector store: {backend}")
    if blocked:
        warnings.append(f"CourtListener's rate limit was reached while researching {j}; its results may be incomplete.")
    return evidence, log, warnings   # (the collect step warns if a jurisdiction ended up with nothing)


def make_researcher_node(deps: Dependencies):
    """The graph node. It receives ONE task (via LangGraph's Send) and returns its evidence.
    The `evidence`, `log` and `warnings` keys are concatenated across all parallel researchers."""

    def researcher_node(payload) -> dict:
        evidence, log, warnings = research_jurisdiction(
            payload["task"], payload.get("matter", ""), payload["depth"], deps)
        return {"evidence": evidence, "log": log, "warnings": warnings}

    return researcher_node
