"""WRITER agent: drafts (and, when told to, revises) the memo.

Safety rules baked into the prompt - the verifier then CHECKS them with plain code:
  * the writer may only use the numbered SOURCES it is given;
  * every sentence stating law must end with source tags like [E3];
  * cases must be cited exactly as the source line shows them;
  * statute numbers may only be mentioned if they appear in the source text.
"""
from __future__ import annotations

import re

from jurismind import config as settings
from jurismind.audit import normalize_tags
from jurismind.llm import PromptTooLarge
from jurismind.sources import format_sources
from jurismind.state import JurisMindState
from jurismind.textutil import shorten, word_count

WRITER_SYSTEM = """You are a senior associate drafting a legal due-diligence memo for a partner.
You may ONLY use the numbered SOURCES provided in the user message.

HARD RULES
1. Every sentence that states law (a holding, rule, test or statute) must end with source tags such as [E3] or [E3][E5]. Write tags with plain ASCII square brackets exactly like [E3]; never use 【 】 or any other bracket style. Never invent a tag.
2. Cite a case exactly as its source line shows it: Case name, reporter citation (year), then the tag. If the source says "no reporter citation", cite it by case name and court only. Never write a citation that is not in SOURCES.
3. Mention a statute or section number ONLY if it appears in the source text. Do not rely on your memory of the law.
4. If the sources do not cover a point or a jurisdiction, write "No authority retrieved on this point." Do not guess.
5. Passages are excerpts. Say "suggests" or "indicates" rather than overstating what a case held.

OUTPUT: Markdown, no title, exactly these sections in this order:
## Question Presented
## Short Answer
## Facts and Assumptions
## Analysis
(one ### subsection per jurisdiction)
## Cross-Jurisdiction Comparison
(a Markdown table: Jurisdiction | Rule | Risk (High/Medium/Low) | Key authority)
## Risk Assessment and Recommendations
(3 to 5 bullets)
Length: 700-900 words in total. Do NOT add a citation table, a disclaimer, or a list of sources: those are added automatically."""


def build_writer_prompt(state: JurisMindState, feedback: str, previous: str) -> str:
    sources = state.get("sources", [])
    covered = {s.jurisdiction for s in sources}
    missing = [j for j in state.get("jurisdictions", []) if j not in covered]
    parts = [
        f"MATTER:\n{shorten(state.get('matter', ''), 700)}",
        f"ISSUES TO ANALYSE:\n{shorten(state.get('issues', ''), 500)}",
        "JURISDICTIONS: " + ", ".join(state.get("jurisdictions", [])),
    ]
    if state.get("sub_issues"):
        parts.append("SUB-ISSUES:\n" + "\n".join(f"- {s}" for s in state["sub_issues"]))
    parts.append("SOURCES:\n" + format_sources(sources))
    if missing:
        parts.append("NO SOURCES WERE RETRIEVED FOR: " + ", ".join(missing)
                     + ". In those sections write 'No authority retrieved.' and recommend further research.")
    if feedback:
        if previous:
            parts.append("PREVIOUS DRAFT:\n" + previous)
        parts.append("PROBLEMS TO FIX (fix every one; keep everything else that is correct):\n" + feedback)
        parts.append("Rewrite the complete memo now.")
    else:
        parts.append("Write the memo now.")
    return "\n\n".join(parts)


def clean_markdown(text: str) -> str:
    """Models sometimes wrap the answer in ```markdown fences or add a '# Title' line."""
    text = re.sub(r"^\s*```(?:markdown|md)?\s*\n", "", text.strip(), flags=re.IGNORECASE)
    text = re.sub(r"\n```\s*$", "", text)
    text = re.sub(r"^# .+\n+", "", text)   # we add our own title and header block
    return normalize_tags(text).strip()    # 【E1】 -> [E1]


def make_writer_node(llm):
    def writer_node(state: JurisMindState) -> dict:
        feedback = (state.get("writer_feedback") or "").strip()
        is_revision = bool(feedback)
        revision = state.get("revision_count", 0) + (1 if is_revision else 0)
        label = f"writer-v{revision + 1}"
        previous = state.get("draft", "") if is_revision else ""
        kwargs = dict(max_tokens=settings.WRITER_MAX_TOKENS, effort="low", temperature=0.2, label=label)
        try:
            text = llm.ask(WRITER_SYSTEM, build_writer_prompt(state, feedback, previous), **kwargs)
        except PromptTooLarge:
            if not previous:
                raise
            # the previous draft made the prompt too big: rewrite from the sources + feedback alone
            text = llm.ask(WRITER_SYSTEM, build_writer_prompt(state, feedback, ""), **kwargs)
        draft = clean_markdown(text)
        what = f"revision {revision}" if is_revision else "first draft"
        return {
            "draft": draft,
            "revision_count": revision,
            "writer_feedback": "",
            "log": [f"Writer: {what} ({word_count(draft)} words)"],
        }

    return writer_node
