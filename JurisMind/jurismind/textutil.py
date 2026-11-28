"""Small text helpers shared by several modules (kept here so nothing is copy-pasted)."""
import re

_TAG_RE = re.compile(r"<[^>]+>")
# Inline tags (highlighting, links, emphasis) sit INSIDE words and citations, e.g. "1 <mark>Cal</mark>. 1",
# so they must disappear WITHOUT leaving a space. Block tags (<p>, <br>, <div>) become a space.
_INLINE_TAG_RE = re.compile(r"</?(?:mark|em|strong|b|i|u|span|a|sup|sub)(?:\s[^>]*)?>", re.IGNORECASE)
_WS_RE = re.compile(r"\s+")


def strip_html(text: str) -> str:
    """Remove HTML tags and collapse whitespace. CourtListener returns HTML-ish text."""
    return _WS_RE.sub(" ", _TAG_RE.sub(" ", _INLINE_TAG_RE.sub("", text or ""))).strip()


def normalize_ws(text: str) -> str:
    """Collapse any run of whitespace (spaces, newlines, tabs) into a single space."""
    return _WS_RE.sub(" ", text or "").strip()


def estimate_tokens(text: str) -> int:
    """Rough token count without needing a tokenizer.

    We use ~3 characters per token on purpose: legal text is full of numbers and
    citations, which cost more tokens than plain English. Over-estimating is SAFE here
    because we only use this to stay under Groq's per-minute token limit.
    """
    return len(text or "") // 3 + 1


def shorten(text: str, max_chars: int) -> str:
    """Cut text to max_chars at a word boundary and add an ellipsis if it was cut."""
    text = normalize_ws(text)
    if len(text) <= max_chars:
        return text
    cut = text[:max_chars].rsplit(" ", 1)[0]
    return cut.rstrip(" ,;:.") + " …"


def word_count(text: str) -> int:
    return len((text or "").split())
