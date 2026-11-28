"""Helpers that look at the DRAFT TEXT: find [E#] source tags, measure how well claims are
tagged, and build the claim -> source audit trail a partner can review.

The writer is told to end every sentence that states law with tags like [E3] or [E2][E5].
E3 is a label for one retrieved source (see sources.py). Because tags are plain text, we can
check and audit them with ordinary code - no LLM involved.
"""
from __future__ import annotations

import re

from jurismind.state import Evidence
from jurismind.textutil import normalize_ws, shorten

# matches [E3], [E3, E5], [E3][E5] (the second form is just two matches)
TAG_RE = re.compile(r"\[(E\d+(?:\s*[,;]\s*E\d+)*)\]")
# gpt-oss models like to write citations as 【E3】 (full-width brackets), sometimes with a "†L5-L9" suffix.
# We rewrite every such variant to plain [E3] BEFORE doing anything else with the draft.
_ODD_TAG_RE = re.compile(r"[\[【〔［]\s*(E\d+(?:\s*[,;，、]\s*E\d+)*)\s*(?:[†‡][^\]】〕］]*)?[\]】〕］]")


def normalize_tags(text: str) -> str:
    """Turn 【E1】, ［E1］, [E1†L3-L5], [E1; E2] ... into the standard form [E1] / [E1, E2]."""
    return _ODD_TAG_RE.sub(lambda m: "[" + re.sub(r"\s*[;，、]\s*", ", ", m.group(1)) + "]", text or "")
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z\[\"(])")
_SKIP_SECTIONS = {"question presented", "facts and assumptions"}  # these describe the deal, not the law


def extract_tags(text: str) -> list[str]:
    """All source labels used in `text`, in order, e.g. ['E1', 'E3', 'E1']."""
    labels: list[str] = []
    for group in TAG_RE.findall(normalize_tags(text)):
        labels.extend(re.findall(r"E\d+", group))
    return labels


def strip_tags(text: str) -> str:
    return normalize_ws(TAG_RE.sub("", normalize_tags(text)))


def _claim_units(draft: str, skip_deal_sections: bool = True) -> list[str]:
    """Split the draft into sentence-like units that make legal claims.
    Headings and table separators are ignored; table rows count as one unit each."""
    units: list[str] = []
    section = ""
    for raw in normalize_tags(draft).splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("#"):
            section = line.lstrip("#").strip().lower()
            continue
        if skip_deal_sections and section in _SKIP_SECTIONS:
            continue
        if re.fullmatch(r"\|?[\s:\-|]+\|?", line):          # table separator row
            continue
        if line.startswith("|"):
            cells = [c.strip() for c in line.strip("|").split("|")]
            if cells and cells[0].lower() in {"jurisdiction", "issue"}:  # table header row
                continue
            units.append(line)
            continue
        line = re.sub(r"^([-*•]|\d+[.)])\s+", "", line)      # bullet / number prefix
        for sentence in _SENTENCE_SPLIT.split(line):
            if len(sentence.split()) >= 6:                   # ignore tiny fragments
                units.append(sentence)
    return units


def coverage_ratio(draft: str) -> float:
    """Share of claim-units that carry at least one [E#] tag (0.0 - 1.0)."""
    units = _claim_units(draft)
    if not units:
        return 0.0
    return sum(1 for u in units if TAG_RE.search(u)) / len(units)


def coverage_score(ratio: float) -> int:
    """Map the tagged-share to the 1-5 rubric scale (deterministic, so it is reproducible)."""
    for threshold, score in ((0.90, 5), (0.75, 4), (0.60, 3), (0.40, 2)):
        if ratio >= threshold:
            return score
    return 1


def build_audit_trail(draft: str, sources: list[Evidence]) -> list[dict]:
    """One row per tagged claim: the sentence, and the source(s) it rests on."""
    by_label = {s.label: s for s in sources if s.label}
    rows: list[dict] = []
    for unit in _claim_units(draft):
        labels = list(dict.fromkeys(extract_tags(unit)))      # unique, keep order
        if not labels:
            continue
        rows.append({
            "claim": shorten(strip_tags(unit.strip("| ")), 280),
            "sources": [
                {
                    "label": lab,
                    "title": by_label[lab].title if lab in by_label else "(unknown source)",
                    "citation": by_label[lab].citation if lab in by_label else None,
                    "url": by_label[lab].url if lab in by_label else "",
                    "excerpt": shorten(by_label[lab].text, 220) if lab in by_label else "",
                }
                for lab in labels
            ],
        })
    return rows
