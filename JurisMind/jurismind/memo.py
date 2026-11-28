"""Final memo assembly (the 'finalize' step) and Word (.docx) export.

The LLM writes only the BODY of the memo. Everything a partner relies on for trust is built
here by plain code: the header, the status banner, the citation-verification table, the
list of sources, the claim-to-source audit trail, and the limitations section.
"""
from __future__ import annotations

import re
from datetime import date
from io import BytesIO
from typing import Optional

from jurismind.audit import build_audit_trail, extract_tags
from jurismind.state import Citation, Evidence, JurisMindState
from jurismind.textutil import shorten

LIMITATIONS = [
    "**AI-generated draft.** This is not legal advice. A licensed attorney must review, correct and adopt it before use.",
    "**Coverage.** Only state supreme-court and appellate opinions found in CourtListener for the listed jurisdictions "
    "(plus statute pages found on official legal websites when statute search is enabled). Federal law, trial-court "
    "decisions and other jurisdictions are not covered.",
    "**What verification means.** Case citations are checked against CourtListener (the citation exists, matches the case "
    "name written next to it, and comes from the retrieved sources). Statute references are only checked for presence in "
    "the retrieved text; they are not independently verified.",
    "**Not checked.** Whether a case was later overruled, superseded or limited (no citator such as KeyCite or Shepard's), "
    "and recent legislative changes.",
    "**Excerpts only.** The analysis rests on passages of opinions. Read the full opinion before relying on any holding.",
]

_KIND_LABEL = {"case": "Case (reporter cite)", "url": "Case (URL)", "statute": "Statute", "tag": "Source tag"}
_FLAG_LABEL = {"name_mismatch": "case name does not match", "not_in_evidence": "not in retrieved sources"}
_STATUS_LABEL = {
    "verified": "✅ verified", "ambiguous": "⚠️ ambiguous", "not_found": "❌ not found",
    "invalid": "❌ invalid format", "unchecked": "❔ unchecked",
}


def _cell(text: object) -> str:
    """Make text safe inside a Markdown table cell."""
    return re.sub(r"\s+", " ", str(text or "")).replace("|", "/").strip()


def citation_result_label(c: Citation) -> str:
    """Human-readable verdict for one Citation (used by the memo AND the web UI)."""
    if c.kind == "statute":
        return "✅ appears in retrieved text" if c.status == "verified" else "❌ not in any retrieved source"
    if c.kind == "tag":
        return "❌ no such source"
    if c.flags:
        return "⚠️ " + "; ".join(_FLAG_LABEL.get(f, f) for f in c.flags)
    return _STATUS_LABEL.get(c.status, c.status)


# ---------------------------------------------------------------------------------
def _banner(status: str, warnings: list[str], critic_mean: float, used_critic: bool) -> str:
    if status == "verified":
        text = ("**Status: citations verified.** Every case citation was found in CourtListener, matches its case "
                "name, and comes from the retrieved sources.")
        if used_critic and critic_mean:
            text += f" Quality score: {critic_mean:.1f}/5."
        text += " Statutes were checked only against the retrieved text."
        return "> " + text
    if status == "no_sources":
        return "> **Status: no memo drafted.** No authority could be retrieved, so nothing was written (to avoid guessing)."
    lines = ["> **Status: NEEDS REVIEW. Do not rely on this draft without checking the items below.**"]
    lines += [f"> - {w}" for w in warnings]
    return "\n".join(lines)


def build_final_memo(
    *,
    matter: str,
    jurisdictions: list[str],
    draft: str,
    sources: list[Evidence],
    citations: list[Citation],
    audit: list[dict],
    warnings: list[str],
    status: str,
    critic_mean: float = 0.0,
    used_critic: bool = True,
    today: Optional[date] = None,
) -> str:
    today = today or date.today()
    re_line = shorten(matter.strip().splitlines()[0] if matter.strip() else "(no description)", 160)
    out = [
        "# Legal Due-Diligence Memorandum", "",
        "**TO:** Supervising Partner  ",
        "**FROM:** JurisMind (AI-assisted draft)  ",
        f"**DATE:** {today.strftime('%B %d, %Y').replace(' 0', ' ')}  ",
        f"**RE:** {re_line}  ",
        f"**JURISDICTIONS:** {', '.join(jurisdictions)}", "",
        _banner(status, warnings, critic_mean, used_critic), "",
    ]
    if status == "no_sources":
        out += ["## Limitations", ""] + [f"- {x}" for x in LIMITATIONS]
        return "\n".join(out)

    out += ["---", "", draft.strip(), "", "---", ""]

    # Appendix A - citation verification
    out += ["## Appendix A: Citation Verification", ""]
    if citations:
        out += ["| Citation | Type | Result | Matched source |", "|---|---|---|---|"]
        for c in citations:
            raw = shorten(c.raw, 70)
            matched = c.matched_case_name or (c.detail if c.kind in {"statute", "url"} else "") or ""
            out.append(f"| {_cell(raw)} | {_KIND_LABEL.get(c.kind, c.kind)} | {_cell(citation_result_label(c))} | {_cell(shorten(matched, 90))} |")
    else:
        out.append("No reporter citations or statute references were detected in the draft.")
    out.append("")

    # Appendix B - sources retrieved
    cited = set(extract_tags(draft))
    out += ["## Appendix B: Sources Retrieved", "",
            "| Tag | Source | Citation | Court / date | Link | Cited in memo |", "|---|---|---|---|---|---|"]
    for s in sources:
        court_date = " / ".join(x for x in [s.court or "", (s.date_filed or "")[:10]] if x)
        link = f"[open]({s.url})" if s.url else ""
        out.append(f"| {s.label} | {_cell(s.title)} | {_cell(s.citation or 'none')} | {_cell(court_date)} | {link} | "
                   f"{'yes' if s.label in cited else 'no'} |")
    out.append("")

    # Appendix C - audit trail
    out += ["## Appendix C: Claim-to-Source Audit Trail", ""]
    if audit:
        out += ["| # | Claim | Source(s) |", "|---|---|---|"]
        for i, row in enumerate(audit[:40], 1):
            srcs = "; ".join(f"[{s['label']}] {shorten(s['title'], 50)}" for s in row["sources"])
            out.append(f"| {i} | {_cell(row['claim'])} | {_cell(srcs)} |")
        if len(audit) > 40:
            out.append(f"\n(+ {len(audit) - 40} more rows not shown)")
    else:
        out.append("No tagged claims were found in the draft.")
    out += ["", "## Limitations", ""] + [f"- {x}" for x in LIMITATIONS]
    return "\n".join(out)


# ---------------------------------------------------------------------------------
# LangGraph node
# ---------------------------------------------------------------------------------
def finalize_node(state: JurisMindState) -> dict:
    """Last step: decide the overall status and assemble the final memo."""
    sources = state.get("sources", [])
    revisions = state.get("revision_count", 0)
    use_critic = state.get("use_critic", True)
    new_warnings: list[str] = []

    if not sources:
        status = "no_sources"
    else:
        unavailable = state.get("verification_unavailable", False)
        verified = bool(state.get("verification_passed")) and not unavailable
        critic_ok = (not use_critic) or bool(state.get("critic_passed", False))
        # Research gaps: a jurisdiction with no CASE LAW retrieved, or a memo that cites no case at all,
        # cannot be called "verified" even if every citation it does contain checks out.
        case_jurisdictions = {s.jurisdiction for s in sources if s.source_type == "case"}
        gaps = [j for j in state.get("jurisdictions", []) if j not in case_jurisdictions]
        case_labels = {s.label for s in sources if s.source_type == "case"}
        draft_cites_case = (bool(set(extract_tags(state.get("draft", ""))) & case_labels)
                            or any(c.kind in {"case", "url"} for c in state.get("citations", [])))
        if not draft_cites_case:
            new_warnings.append("The memo cites no case law, so no case citation could be verified.")
        status = "verified" if (verified and critic_ok and not gaps and draft_cites_case) else "needs_review"
        if gaps and verified:
            new_warnings.append("Research is incomplete: no case law was retrieved for " + ", ".join(gaps) + ".")
        if not verified and not unavailable:
            new_warnings.append(
                f"Citation verification still failed after {revisions} revision(s). See Appendix A; "
                "do not rely on any flagged citation.")
        if verified and use_critic and not critic_ok:
            new_warnings.append(
                f"The draft passed citation checks but stayed below the quality bar "
                f"(mean {state.get('critic_mean', 0):.1f}/5) after {revisions} revision(s). Read it critically.")

    all_warnings = list(dict.fromkeys(list(state.get("warnings", [])) + new_warnings))
    audit = build_audit_trail(state.get("draft", ""), sources) if sources else []
    memo = build_final_memo(
        matter=state.get("matter", ""), jurisdictions=state.get("jurisdictions", []),
        draft=state.get("draft", ""), sources=sources, citations=state.get("citations", []),
        audit=audit, warnings=all_warnings, status=status,
        critic_mean=state.get("critic_mean", 0.0), used_critic=use_critic,
    )
    return {"final_memo": memo, "audit_trail": audit, "status": status, "warnings": new_warnings,
            "log": [f"Finalize: memo assembled (status: {status})"]}


# ---------------------------------------------------------------------------------
# Word (.docx) export - a small Markdown-to-Word converter for the subset we produce
# ---------------------------------------------------------------------------------
_LINK_RE = re.compile(r"\[([^\]]+)\]\(([^)]+)\)")
_BOLD_RE = re.compile(r"(\*\*[^*]+\*\*)")


def _add_runs(paragraph, text: str) -> None:
    """Add text to a Word paragraph, turning **bold** into bold runs and links into 'text (url)'."""
    text = _LINK_RE.sub(lambda m: f"{m.group(1)} ({m.group(2)})", text)
    for piece in _BOLD_RE.split(text):
        if piece.startswith("**") and piece.endswith("**") and len(piece) > 4:
            paragraph.add_run(piece[2:-2]).bold = True
        elif piece:
            paragraph.add_run(piece)


def _split_row(line: str) -> list[str]:
    return [c.strip() for c in line.strip().strip("|").split("|")]


def markdown_to_docx(markdown: str) -> bytes:
    """Convert our memo Markdown (headings, paragraphs, bullets, tables, quotes) to a .docx file."""
    from docx import Document          # python-docx; imported here so the rest of the app does not need it
    from docx.shared import Pt, Inches

    doc = Document()
    doc.styles["Normal"].font.name = "Calibri"
    doc.styles["Normal"].font.size = Pt(10.5)
    for section in doc.sections:
        section.left_margin = section.right_margin = Inches(1)

    lines = markdown.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i].rstrip()
        stripped = line.strip()
        if not stripped or stripped == "---":
            i += 1
            continue
        heading = re.match(r"^(#{1,3})\s+(.*)", stripped)
        if heading:
            doc.add_heading(heading.group(2), level=len(heading.group(1)))
            i += 1
        elif stripped.startswith("|"):                      # a table: gather all consecutive rows
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                row = _split_row(lines[i])
                if not all(re.fullmatch(r":?-{2,}:?", c) or c == "" for c in row):   # skip |---|---|
                    rows.append(row)
                i += 1
            width = max(len(r) for r in rows)
            table = doc.add_table(rows=len(rows), cols=width)
            table.style = "Table Grid"
            for r, row in enumerate(rows):
                for c in range(width):
                    cell = table.cell(r, c)
                    cell.text = ""
                    _add_runs(cell.paragraphs[0], row[c] if c < len(row) else "")
                    if r == 0:
                        for run in cell.paragraphs[0].runs:
                            run.bold = True
            doc.add_paragraph()
        elif re.match(r"^[-*•]\s+", stripped):
            _add_runs(doc.add_paragraph(style="List Bullet"), re.sub(r"^[-*•]\s+", "", stripped))
            i += 1
        elif re.match(r"^\d+[.)]\s+", stripped):
            _add_runs(doc.add_paragraph(style="List Number"), re.sub(r"^\d+[.)]\s+", "", stripped))
            i += 1
        elif stripped.startswith(">"):
            para = doc.add_paragraph()
            para.paragraph_format.left_indent = Inches(0.3)
            _add_runs(para, re.sub(r"^>\s?", "", stripped).lstrip("- ").strip())
            for run in para.runs:
                run.italic = True
            i += 1
        else:
            _add_runs(doc.add_paragraph(), stripped)
            i += 1

    buffer = BytesIO()
    doc.save(buffer)
    return buffer.getvalue()
