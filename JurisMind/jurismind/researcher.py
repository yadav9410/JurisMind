"""RESEARCHER agents - one per jurisdiction, running in parallel.

What one researcher does (for one jurisdiction, e.g. California):
  1. Ask the LLM for targeted CourtListener search queries, then CLEAN them in code
     (plain ASCII, no state names, balanced quotes) - LLMs love to write fancy Unicode hyphens
     that a search engine cannot match.
  2. Run the searches, merge duplicates, keep the best few cases.
  3. RELEVANCE GATE: only keep text that mentions the topic (e.g. "non-compete"). A search for
     "reasonable scope test" can return a construction case because it contains the word "test";
     the gate stops such cases from ever reaching the writer.
  4. Download the full text of the top case(s), chop it into chunks, store the chunks in the
     vector store, and pull out the chunks most relevant to the legal question.
  5. (Optional) ask Tavily for the statute text from official legal websites.
Every API call is limited (see ratelimit.py) so depth is deliberately small. Nothing here ever
invents text - passages are copied from sources.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, replace

from jurismind import config as settings
from jurismind.deps import Dependencies
from jurismind.llm import LLMError
from jurismind.relevance import is_relevant, looks_like_statute
from jurismind.state import Evidence, ResearchTask
from jurismind.store import Chunk, split_text
from jurismind.textutil import shorten
from jurismind.tools.courtlistener import CourtListenerBudgetError, CourtListenerError

MIN_SNIPPET_CHARS = 120   # a search snippet shorter than this is not useful evidence

QUERY_SYSTEM = """You help a lawyer search CourtListener, a KEYWORD search engine for US court opinions.
IMPORTANT: terms are joined with AND, so every extra word or quoted phrase makes the search NARROWER; too many phrases return nothing.
Write the requested number of DIFFERENT queries:
- Query 1 is PRECISE: at most two quoted phrases, e.g. "covenant not to compete" "legitimate business interest"
- Query 2 is BROAD: at most three terms joined with OR, e.g. "restraint of trade" OR noncompete OR "covenant not to compete"
- Any further query: another angle, same rules.
Rules: plain ASCII only (straight quotes, ordinary hyphens). Do NOT include the state name or generic words such as law, court, test, enforceable. Do not invent statute names; a section number such as "section 16600" is allowed ONLY if you are sure that statute exists.
statute_query: one short web query naming the governing STATUTE, or "" if the law is judge-made (common law).
Reply with ONLY JSON: {"case_queries": ["..."], "statute_query": "..."}"""

_STOP = set("the and for with that this are from have has not under into such may any all can will "
            "whether between about their which when where should would could".split())
_DASHES = dict.fromkeys(map(ord, "\u2010\u2011\u2012\u2013\u2014\u2015\u2212"), "-")


def sanitize_query(query: str, jurisdiction: str = "") -> str:
    """Make an LLM-written query safe for CourtListener.

    * Unicode dashes/quotes -> plain ASCII (a non-breaking hyphen never matches "non-compete").
    * Remove the state name (the court filter already restricts the state, and the word would
      match almost every opinion).
    * Balance the quotes, drop dangling AND/OR, limit the length.
    """
    q = (query or "").translate(_DASHES)
    q = (q.replace("\u201c", '"').replace("\u201d", '"').replace("\u2018", "'").replace("\u2019", "'")
          .replace("\u00a7", " ").replace("\u00a0", " "))
    q = re.sub(r"[^\x00-\x7f]", " ", q)
    if jurisdiction:
        q = re.sub(rf"\b{re.escape(jurisdiction)}\b", " ", q, flags=re.IGNORECASE)
    if q.count('"') % 2:                       # odd number of quotes: the search would break
        q = q.replace('"', "")
    q = re.sub(r'""', " ", q)
    q = re.sub(r"\s+", " ", q).strip()
    q = re.sub(r"^(?:AND|OR)\s+|\s+(?:AND|OR)$", "", q).strip()
    return q[:120]


def _clean_queries(raw, jurisdiction: str = "") -> list[str]:
    if not isinstance(raw, list):
        return []
    out: list[str] = []
    for q in raw:
        cleaned = sanitize_query(str(q), jurisdiction)
        if len(cleaned) >= 3 and cleaned not in out:
            out.append(cleaned)
    return out


def fallback_queries(task: ResearchTask, n: int) -> list[str]:
    """Plain keyword queries built from the issue text - used only if the LLM fails."""
    text = " ".join(task.issues) + " " + task.focus
    words = list(dict.fromkeys(w.lower() for w in re.findall(r"[A-Za-z][A-Za-z-]{3,}", text)
                               if w.lower() not in _STOP))
    candidates = [" ".join(words[:3]), " OR ".join(words[3:6])]
    return [sanitize_query(q, task.jurisdiction) for q in candidates if q][:n] or ["enforceability contract"]


def generate_queries(llm, task: ResearchTask, matter: str, n_queries: int) -> tuple[list[str], str, bool]:
    """Returns (case queries, statute query, used_fallback)."""
    user = (
        f"Jurisdiction (do not put it in the queries): {task.jurisdiction}\n"
        f"Focus: {task.focus or '(none given)'}\nSub-issues: {'; '.join(task.issues)}\n"
        f"Topic terms: {', '.join(task.anchors) or '(none)'}\nMatter: {shorten(matter, 300)}\n"
        f"Number of case_queries: {n_queries}"
    )
    try:
        data = llm.ask_json(QUERY_SYSTEM, user, max_tokens=700, effort="low", fast=True,
                            label=f"queries-{task.jurisdiction}")
    except LLMError:
        data = None
    queries = _clean_queries((data or {}).get("case_queries"), task.jurisdiction)[:n_queries]
    statute_query = sanitize_query(str((data or {}).get("statute_query") or ""), "")[:150]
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
    anchors = task.anchors
    log: list[str] = []
    warnings: list[str] = []
    blocked = False
    off_topic = 0

    # 1. queries ---------------------------------------------------------------------
    queries, statute_query, used_fallback = generate_queries(deps.llm, task, matter, depth["queries"])
    log.append(f"{j}: queries" + (" (fallback keywords)" if used_fallback else "") + ": " + " | ".join(queries))

    # 2. search + merge ----------------------------------------------------------------
    hits: dict[str, _Hit] = {}
    for q in queries:
        try:
            results = deps.courtlistener.search_opinions(q, j, max_results=settings.MAX_CASES_PER_JURISDICTION + 1)
        except CourtListenerBudgetError as exc:
            blocked = True
            log.append(f"{j}: CourtListener limit reached ({exc})")
            break
        except CourtListenerError as exc:
            log.append(f"{j}: search failed for '{q}' ({str(exc)[:100]})")
            continue
        log.append(f"{j}: query '{q}' -> {len(results)} result(s)")
        merge_hits(hits, results)
    cases = rank_cases(hits)[: settings.MAX_CASES_PER_JURISDICTION]
    # Cases whose search snippet already shows the topic go first (the sort is stable, so the
    # normal ranking is kept otherwise). This decides which case gets the precious full-text download.
    if anchors:
        cases.sort(key=lambda c: not is_relevant(c.text, anchors))

    # 3. full text for the top case(s) -> vector store -> best chunks -----------------------
    store = deps.store_factory()
    query_text = f"{task.focus} {' '.join(task.issues)}".strip()
    per_case: list[list[Evidence]] = []
    fulltext_tries = 0
    for ev in cases:
        passages: list[Evidence] = []
        full = ""
        if fulltext_tries < depth["fulltext"] and ev.opinion_id and not blocked:
            fulltext_tries += 1
            try:
                full = deps.courtlistener.get_opinion_text(ev.opinion_id, max_chars=settings.OPINION_MAX_CHARS)
            except CourtListenerBudgetError as exc:
                blocked = True
                log.append(f"{j}: CourtListener limit reached while downloading an opinion ({exc})")
            except CourtListenerError as exc:
                log.append(f"{j}: could not download '{ev.title}' ({str(exc)[:100]})")
            if full:
                where = {"evidence_id": ev.evidence_id}
                store.add([Chunk(t, dict(where)) for t in split_text(full, settings.CHUNK_CHARS)])
                best = store.query(query_text or ev.title, k=3, where=where)
                good = [c for c in best if is_relevant(c.text, anchors)]
                if not good and is_relevant(full, anchors):     # topic is in the opinion, just not in these chunks
                    good = [c for c in store.query(" ".join(anchors), k=3, where=where) if is_relevant(c.text, anchors)]
                passages = [replace(ev, text=shorten(c.text, settings.PASSAGE_CHARS)) for c in good[:2]]
                if not passages:
                    off_topic += 1
                    log.append(f"{j}: dropped '{ev.title}' (opinion does not discuss the topic)")
                    continue
        if not passages and not full and len(ev.text) >= MIN_SNIPPET_CHARS:   # fall back to the search snippet
            if is_relevant(ev.text, anchors):
                passages = [replace(ev, text=shorten(ev.text, settings.PASSAGE_CHARS))]
            else:
                off_topic += 1
                log.append(f"{j}: dropped '{ev.title}' (snippet is off-topic)")
        per_case.append(passages)
    backend = store.backend
    store.close()
    evidence = interleave(per_case, settings.PASSAGES_PER_JURISDICTION)

    # 4. statutes (optional) -----------------------------------------------------------
    statutes_found = 0
    if deps.statutes is not None and getattr(deps.statutes, "enabled", False) and statute_query:
        try:
            found = [s for s in deps.statutes.search(statute_query, j, max_results=1)
                     if looks_like_statute(s.title) or is_relevant(f"{s.title} {s.text}", anchors) and anchors]
            evidence = list(found) + evidence      # statutes first: they are dropped last when trimming
            statutes_found = len(found)
        except Exception as exc:  # Tavily problems must never stop the run
            log.append(f"{j}: statute search failed ({type(exc).__name__}); continuing with case law only")

    log.append(f"{j}: {len(cases)} case(s) considered, {fulltext_tries} full text(s) read, {off_topic} off-topic dropped, "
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
