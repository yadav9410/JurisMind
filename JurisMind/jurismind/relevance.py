"""Relevance gate: keep OFF-TOPIC passages away from the writer.

Search engines match words, not meaning. A search for "reasonable scope test" can return a
construction case just because it contains the word "test". So the planner also names a few
TOPIC TERMS (e.g. "non-compete", "covenant not to compete", "restraint of trade"). A passage
is only kept if it contains at least one of them. If nothing relevant survives, the memo says
"No authority retrieved" instead of building an analysis on an unrelated case.

Matching ignores case, spaces and punctuation, so "non-compete", "non compete" and
"noncompete" all count as the same term.
"""
import re

MIN_TERM_CHARS = 5   # shorter terms would match far too much


def squash(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", (text or "").lower())


def clean_terms(raw) -> list[str]:
    """Validate the topic terms the planner returned (a list of strings), dropping junk."""
    terms: list[str] = []
    seen: set[str] = set()
    for item in raw if isinstance(raw, list) else []:
        term = str(item).strip()[:60]
        key = squash(term)
        if len(key) >= MIN_TERM_CHARS and key not in seen:
            seen.add(key)
            terms.append(term)
    return terms[:10]


def is_relevant(text: str, anchors: list[str]) -> bool:
    """True if `text` mentions any topic term. With no usable terms the gate is OFF (always True)."""
    keys = [k for k in (squash(a) for a in anchors or []) if len(k) >= MIN_TERM_CHARS]
    if not keys:
        return True
    blob = squash(text)
    return any(k in blob for k in keys)


def looks_like_statute(title: str) -> bool:
    """Statute pages have titles like 'Texas Business and Commerce Code Section 15.50' or '... Code § 16600'."""
    return bool(re.search(r"(§|\bsection\b|\bcode\b|\bstatutes?\b)", title or "", re.IGNORECASE)
                and re.search(r"\d", title or ""))
