"""Deterministic citation verifier. NO LLM anywhere in this file, on purpose.

Independent checks run on every draft memo:
  1. EXISTENCE      every reporter citation (e.g. "9 Cal. 5th 1130") is looked up in
                    CourtListener, all in ONE API call.
  2. NAME MATCH     the case name written next to a citation must resemble the case the
                    citation really points to (catches a real citation on the wrong case).
  3. EVIDENCE       every cited case must be among the sources the researchers retrieved,
                    so the writer cannot cite cases it only "remembers".
  4. TAGS           every [E#] tag in the draft must be a real source label.
  5. STATUTES       every statute/section number in the draft must appear in the retrieved
                    text. (We cannot independently verify statutes - CourtListener is case
                    law only - so we check they are GROUNDED in what was actually retrieved.)

Cases cited only by CourtListener URL (no reporter citation) are checked against the
evidence set (check 3) only.

Known limits (also stated in the README and in every memo): the name match is a
word-overlap heuristic, and we do not check whether a case was later overruled.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional

from jurismind.audit import extract_tags
from jurismind.state import Citation, Evidence, JurisMindState
from jurismind.tools.courtlistener import CourtListenerClient, CourtListenerError

_OPINION_URL_RE = re.compile(r"https?://(?:www\.)?courtlistener\.com/opinion/(\d+)/")
_CLUSTER_ID_RE = re.compile(r"/opinion/(\d+)/")
_WORD_RE = re.compile(r"[a-z]+")
# "9 Cal. 5th 1130", "44 Cal.4th 937", "347 U.S. 483", "112 N.Y.S.2d 3" ...
_REPORTER_HINT_RE = re.compile(r"\b\d{1,4}\s+[A-Z][A-Za-z0-9.\s]{0,25}?\s\d{1,5}\b")
# "section 16600", "§ 15.50", "sections 16600, 16601 and 16602"
_STATUTE_RE = re.compile(
    r"(?:§§?|\b[Ss]ections?)\s*(\d+(?:\.\d+)*[a-z]?(?:\s*(?:,|and|&|through|-)\s*\d+(?:\.\d+)*[a-z]?)*)"
)
_NUMBER_RE = re.compile(r"\d+(?:\.\d+)*[a-z]?")

_NAME_STOPWORDS = {
    "inc", "llc", "llp", "lp", "co", "corp", "corporation", "company", "ltd",
    "the", "and", "see", "also", "but", "cf", "accord", "per", "state", "people",
}
_WINDOW_CHARS = 100   # how much text before a citation we inspect for the case name
_NAME_OVERLAP_MIN = 0.5


@dataclass
class VerificationReport:
    passed: bool
    citations: list[Citation] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)
    url_cites_checked: int = 0

    @property
    def feedback(self) -> str:
        """Plain-text instructions for the writer's next revision."""
        if self.passed:
            return "All citations verified."
        lines = ["Fix these citation problems. Cite only the provided sources, using their [E#] tags:"]
        lines += [f"- {p}" for p in self.problems]
        return "\n".join(lines)


# ---------------------------------------------------------------------------------
# case-name matching
# ---------------------------------------------------------------------------------
def _tokens(text: str) -> set[str]:
    return {t for t in _WORD_RE.findall(text.lower()) if len(t) > 2 and t not in _NAME_STOPWORDS}


def _overlap(wanted: set[str], have: set[str]) -> float:
    return len(wanted & have) / len(wanted) if wanted else 1.0


def name_matches(window: str, case_name: str) -> bool:
    """True if the draft text next to a citation resembles the real case name.

    Passes if at least half the distinctive words of the full name appear, OR at least half
    of the first party's words appear (lawyers write short forms like "Edwards, 44 Cal.4th 937").
    """
    have = _tokens(window)
    first_party = re.split(r"\sv\.?\s", case_name, maxsplit=1, flags=re.IGNORECASE)[0]
    return (
        _overlap(_tokens(case_name), have) >= _NAME_OVERLAP_MIN
        or _overlap(_tokens(first_party), have) >= _NAME_OVERLAP_MIN
    )


def _name_windows(draft: str, raw: str, spans: list[tuple[int, int]]) -> list[str]:
    """Text just before each occurrence of `raw`, never reaching back past the previous
    citation (otherwise the previous case's name would be mistaken for this one's)."""
    windows = []
    for m in re.finditer(re.escape(raw), draft):
        prev_end = max((e for _, e in spans if e <= m.start()), default=0)
        windows.append(draft[max(prev_end, m.start() - _WINDOW_CHARS):m.start()])
    return windows


def _cluster_id(url: Optional[str]) -> Optional[str]:
    m = _CLUSTER_ID_RE.search(url or "")
    return m.group(1) if m else None


# ---------------------------------------------------------------------------------
# main entry point
# ---------------------------------------------------------------------------------
def verify_draft(draft: str, evidence: list[Evidence], client: CourtListenerClient) -> VerificationReport:
    evidence_clusters = {e.evidence_id.removeprefix("cl-") for e in evidence if e.evidence_id.startswith("cl-")}
    valid_labels = {e.label for e in evidence if e.label}
    evidence_blob = " ".join(f"{e.title} {e.text}" for e in evidence)
    problems: list[str] = []
    all_citations: list[Citation] = []

    # --- checks 1-3: reporter citations -------------------------------------------
    # Skip the API call entirely when the draft contains nothing that looks like a citation.
    has_reporter_cites = bool(_REPORTER_HINT_RE.search(draft or ""))
    citations = client.lookup_citations(draft) if draft.strip() and has_reporter_cites else []
    spans = [m.span() for c in citations if c.raw for m in re.finditer(re.escape(c.raw), draft)]
    for c in citations:
        if c.status == "not_found":
            problems.append(f"'{c.raw}' was not found in CourtListener. Remove it or replace it with a source you were given.")
        elif c.status == "invalid":
            problems.append(f"'{c.raw}' is not a valid citation format.")
        elif c.status == "ambiguous":
            problems.append(f"'{c.raw}' matches more than one case. Cite the case by name and its [E#] tag only.")
        elif c.status == "unchecked":
            problems.append(f"'{c.raw}' could not be checked ({c.detail or 'lookup incomplete'}). Treat as unverified.")
        else:  # verified: run the two extra checks
            windows = _name_windows(draft, c.raw, spans)  # check EVERY place it appears
            if c.matched_case_name and any(not name_matches(w, c.matched_case_name) for w in windows):
                c.flags.append("name_mismatch")
                problems.append(
                    f"'{c.raw}' is a real citation, but it belongs to '{c.matched_case_name}', "
                    "which does not match the case name written next to it."
                )
            cid = _cluster_id(c.matched_url)
            if cid and cid not in evidence_clusters:
                c.flags.append("not_in_evidence")
                problems.append(
                    f"'{c.raw}' ({c.matched_case_name}) exists but was not in the provided sources. "
                    "Cite only cases that appear in the sources."
                )
    all_citations.extend(citations)

    # --- check 3 for cases cited by CourtListener URL ------------------------------
    url_ids = sorted(set(_OPINION_URL_RE.findall(draft or "")))
    for cid in url_ids:
        in_evidence = cid in evidence_clusters
        all_citations.append(Citation(
            raw=f"{'https://www.courtlistener.com'}/opinion/{cid}/", kind="url",
            status="verified" if in_evidence else "not_found",
            detail=None if in_evidence else "not among the retrieved sources"))
        if not in_evidence:
            problems.append(f"The CourtListener URL for opinion {cid} is not among the provided sources.")

    # --- check 4: evidence tags -----------------------------------------------------
    if valid_labels:
        bad_tags = sorted({t for t in extract_tags(draft) if t not in valid_labels},
                          key=lambda t: int(t[1:]))
        for tag in bad_tags:
            problems.append(f"The tag [{tag}] does not exist. Use only these tags: {', '.join(sorted(valid_labels, key=lambda t: int(t[1:])))}.")
            all_citations.append(Citation(raw=f"[{tag}]", kind="tag", status="not_found",
                                          detail="no such source"))

    # --- check 5: statute numbers must be grounded in retrieved text ------------------
    seen: set[str] = set()
    for group in _STATUTE_RE.findall(draft or ""):
        for number in _NUMBER_RE.findall(group):
            if len(number) < 3 or number in seen:   # ignore "section 2" style references
                continue
            seen.add(number)
            grounded = number in evidence_blob
            all_citations.append(Citation(
                raw=f"§ {number}", kind="statute",
                status="verified" if grounded else "not_found",
                detail=("appears in the retrieved sources (statutes are not independently verified)"
                        if grounded else "does not appear in any retrieved source"),
            ))
            if not grounded:
                problems.append(
                    f"Statute section {number} does not appear in any provided source. "
                    "Remove it, or refer to the statute only as the sources describe it."
                )

    return VerificationReport(passed=not problems, citations=all_citations, problems=problems,
                              url_cites_checked=len(url_ids))


# ---------------------------------------------------------------------------------
# LangGraph node
# ---------------------------------------------------------------------------------
def make_verifier_node(client: CourtListenerClient):
    """Returns the graph node. It reads draft + sources and writes the verdict to the state."""

    def verifier_node(state: JurisMindState, config=None) -> dict:
        try:
            report = verify_draft(state.get("draft", ""), state.get("sources", []), client)
        except CourtListenerError as exc:   # includes "rate limit reached"
            msg = f"Citation verification could not run ({exc})."
            return {
                "verification_passed": False,
                "verification_unavailable": True,
                "verification_feedback": msg,
                "writer_feedback": "",
                "citations": [],
                "warnings": [msg + " Every citation in this memo is UNVERIFIED."],
                "log": [f"Verifier: {msg}"],
            }
        good = sum(1 for c in report.citations if c.status == "verified" and not c.flags)
        log = [f"Verifier: {good}/{len(report.citations)} citations/tags checked OK"
               + ("" if report.passed else f" - {len(report.problems)} problem(s) found")]
        return {
            "citations": report.citations,
            "verification_passed": report.passed,
            "verification_unavailable": False,
            "verification_feedback": report.feedback,
            "writer_feedback": "" if report.passed else report.feedback,
            "log": log + [f"  - {p}" for p in report.problems[:4]],
        }

    return verifier_node
