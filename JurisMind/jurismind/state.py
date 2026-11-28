"""Shared data models and the LangGraph state schema.

Think of the *state* as a shared whiteboard that every agent reads from and writes to.
Each agent (graph node) returns only the keys it wants to change.

Key design rule: the writer may only cite things that exist in `sources`, and every
Citation carries a verdict set by deterministic code (verifier.py), never by an LLM.
"""
from __future__ import annotations

import operator
from dataclasses import dataclass, field
from typing import Annotated, Literal, Optional, TypedDict

SourceType = Literal["case", "statute"]
CitationStatus = Literal["unchecked", "verified", "ambiguous", "not_found", "invalid"]
CitationKind = Literal["case", "url", "statute", "tag"]


@dataclass
class Evidence:
    """One retrieved passage of authority (a piece of a court opinion or a statute page)."""
    evidence_id: str            # "cl-<cluster id>" for cases, "web-<hash>" for statute pages
    jurisdiction: str
    source_type: SourceType
    title: str
    url: str
    text: str                   # the passage itself
    citation: Optional[str] = None   # reporter citation, e.g. "9 Cal. 5th 1130" (None if unpublished/new)
    date_filed: Optional[str] = None
    court: Optional[str] = None
    opinion_id: Optional[int] = None  # needed to download the full opinion text
    label: Optional[str] = None       # "E1", "E2", ... assigned by the collect step


@dataclass
class Citation:
    """A citation found in the draft, plus the verifier's verdict.

    status "not_found" means "not in CourtListener's database". That is strong evidence of
    a hallucination but not proof (coverage has gaps), so the UI says "could not verify".
    """
    raw: str
    status: CitationStatus = "unchecked"
    matched_url: Optional[str] = None
    matched_case_name: Optional[str] = None
    detail: Optional[str] = None
    flags: list[str] = field(default_factory=list)  # e.g. "name_mismatch", "not_in_evidence"
    kind: CitationKind = "case"


@dataclass
class ResearchTask:
    """One unit of work for one researcher agent (one jurisdiction)."""
    jurisdiction: str
    issues: list[str] = field(default_factory=list)
    focus: str = ""   # jurisdiction-specific angle, written by the planner
    anchors: list[str] = field(default_factory=list)   # topic terms for the relevance gate


class JurisMindState(TypedDict, total=False):
    # ---- inputs (set by the UI) -------------------------------------------------
    matter: str                 # facts / context of the deal
    jurisdictions: list[str]
    issues: str                 # what the lawyer wants analysed
    max_revisions: int
    use_critic: bool
    depth: dict                 # {"queries": n, "fulltext": m}

    # ---- planner ----------------------------------------------------------------
    sub_issues: list[str]
    tasks: list[ResearchTask]

    # ---- researchers (run in parallel; the reducers CONCATENATE their outputs) ---
    evidence: Annotated[list[Evidence], operator.add]
    log: Annotated[list[str], operator.add]        # human-readable progress lines
    warnings: Annotated[list[str], operator.add]

    # ---- collect ----------------------------------------------------------------
    sources: list[Evidence]     # deduplicated, labelled E1..En, trimmed to the token budget

    # ---- writer / verifier / critic loop ---------------------------------------
    draft: str
    writer_feedback: str        # what the writer must fix (empty = first draft)
    revision_count: int
    citations: list[Citation]
    verification_passed: bool
    verification_unavailable: bool
    verification_feedback: str
    critic_scores: dict
    critic_mean: float
    critic_passed: bool
    critic_feedback: str

    # ---- finalize ---------------------------------------------------------------
    final_memo: str
    audit_trail: list[dict]
    status: str                 # "verified" | "needs_review" | "no_sources"
