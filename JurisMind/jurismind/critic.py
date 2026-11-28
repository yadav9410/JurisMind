"""CRITIC agent: an LLM-as-judge with a written rubric (scores 1-5).

Three rubric dimensions:
  * completeness      - judged by the LLM
  * legal_accuracy    - judged by the LLM (are claims supported by the cited source?)
  * citation_coverage - computed by plain code (share of legal claims carrying [E#] tags),
                        because it is measurable - a deterministic metric beats an opinion.
The pass/fail decision is made by code from the numbers, not by the LLM.
The critic only runs AFTER the verifier passed (no point judging a draft with fake citations).
"""
from __future__ import annotations

from typing import Optional

from jurismind import config as settings
from jurismind.audit import coverage_ratio, coverage_score
from jurismind.llm import LLMError
from jurismind.state import Evidence, JurisMindState
from jurismind.textutil import shorten

CRITIC_SYSTEM = """You are a strict reviewing partner. Score the draft memo against the SOURCES.
Scales (integers 1-5):
completeness: 5 = every requested jurisdiction and section is covered with a clear answer; 3 = a jurisdiction or section is thin; 1 = major parts missing.
legal_accuracy: 5 = every legal statement is supported by its cited source and not overstated; 3 = some claims stretch or mischaracterize a source; 1 = several unsupported or wrong claims.
Reply with ONLY JSON: {"completeness": n, "legal_accuracy": n, "feedback": "<=60 words: the most important concrete fixes", "unsupported_claims": ["up to 3 short quotes from the draft"]}"""


def _score(value) -> Optional[int]:
    try:
        n = int(round(float(value)))
    except (TypeError, ValueError):
        return None
    return max(1, min(5, n))


def parse_scores(data: Optional[dict]) -> Optional[dict]:
    """Validate the critic's JSON. Returns None if the scores are unusable."""
    if not isinstance(data, dict):
        return None
    completeness, accuracy = _score(data.get("completeness")), _score(data.get("legal_accuracy"))
    if completeness is None or accuracy is None:
        return None
    unsupported = data.get("unsupported_claims")
    return {
        "completeness": completeness,
        "legal_accuracy": accuracy,
        "feedback": str(data.get("feedback") or "").strip(),
        "unsupported": [str(x) for x in unsupported][:3] if isinstance(unsupported, list) else [],
    }


def passes_bar(scores: dict, min_mean: float, min_score: int) -> tuple[bool, float]:
    mean = sum(scores.values()) / len(scores)
    return (mean >= min_mean and min(scores.values()) >= min_score), mean


def build_critic_prompt(draft: str, sources: list[Evidence], matter: str) -> str:
    lines = [f"[{s.label}] {s.title}" + (f", {s.citation}" if s.citation else "") + f": {shorten(s.text, 240)}"
             for s in sources]
    return f"MATTER: {shorten(matter, 300)}\n\nSOURCES:\n" + "\n".join(lines) + f"\n\nDRAFT MEMO:\n{draft}"


def make_critic_node(llm):
    def critic_node(state: JurisMindState) -> dict:
        draft = state.get("draft", "")
        ratio = coverage_ratio(draft)
        coverage = coverage_score(ratio)
        try:
            data = llm.ask_json(CRITIC_SYSTEM, build_critic_prompt(draft, state.get("sources", []), state.get("matter", "")),
                                max_tokens=700, effort="low", label="critic")
        except LLMError as exc:
            data, error = None, str(exc)[:100]
        else:
            error = ""
        parsed = parse_scores(data)
        if parsed is None:   # critic unusable: do not block the memo, but say so
            return {
                "critic_scores": {}, "critic_mean": 0.0, "critic_passed": True, "critic_feedback": "",
                "writer_feedback": "",
                "warnings": ["The quality critic was unavailable, so this draft was not quality-scored."
                             + (f" ({error})" if error else "")],
                "log": ["Critic: unavailable - quality gate skipped"],
            }
        scores = {"completeness": parsed["completeness"], "legal_accuracy": parsed["legal_accuracy"],
                  "citation_coverage": coverage}
        passed, mean = passes_bar(scores, settings.QUALITY_MIN_MEAN, settings.QUALITY_MIN_SCORE)
        feedback = parsed["feedback"]
        if coverage < 4:
            feedback += f" Only {ratio:.0%} of legal claims carry [E#] tags; tag every sentence that states law."
        if parsed["unsupported"]:
            feedback += " Possibly unsupported: " + "; ".join(parsed["unsupported"])
        feedback = feedback.strip()
        return {
            "critic_scores": scores, "critic_mean": mean, "critic_passed": passed, "critic_feedback": feedback,
            "writer_feedback": "" if passed else (feedback or "Improve completeness, accuracy and tagging."),
            "log": [f"Critic: completeness {scores['completeness']}, accuracy {scores['legal_accuracy']}, "
                    f"citation coverage {coverage} ({ratio:.0%} tagged) -> mean {mean:.1f} "
                    + ("PASS" if passed else "below the bar")],
        }

    return critic_node
