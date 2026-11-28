"""Central configuration for JurisMind.

Everything you might want to tune lives in this one file. Secrets (API keys) are NOT
written here - they are read from Streamlit secrets first, then environment variables:
  * locally:           a `.env` file (copy `.env.example`) or `.streamlit/secrets.toml`
  * Streamlit Cloud:   App settings → Secrets (TOML)
"""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()  # reads .env if present; harmless if it is not


def _setting(name: str, default: str = "") -> str:
    """Read a Streamlit secret first, then fall back to the process environment.

    Importing Streamlit lazily keeps the core package usable from CLI scripts and tests.
    A missing local secrets.toml is normal, so all Streamlit secret lookup errors are
    treated as an empty value rather than an application failure.
    """
    try:
        import streamlit as st
        value = st.secrets.get(name)
        if value is not None and str(value).strip():
            return str(value).strip()
    except Exception:
        pass
    return os.getenv(name, default)


def _int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except ValueError:
        return default


def _float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except ValueError:
        return default


ROOT = Path(__file__).resolve().parent.parent
CACHE_ROOT = ROOT / ".cache"
CACHE_DIR = CACHE_ROOT / "courtlistener"          # saved API responses (see courtlistener.py)
DEMO_FILE = ROOT / "examples" / "demo_result.json"  # optional saved example run for the live demo

# ----------------------------------------------------------------------------------
# CourtListener (case law + citation verification)
# ----------------------------------------------------------------------------------
COURTLISTENER_BASE_URL = "https://www.courtlistener.com/api/rest/v4"
COURTLISTENER_SITE_URL = "https://www.courtlistener.com"
COURTLISTENER_TOKEN = _setting("COURTLISTENER_TOKEN")

# Official default limits for a free authenticated account (check your profile page; if
# you have a membership or a bigger quota, raise these in .env).
CL_PER_MINUTE = _int("COURTLISTENER_PER_MINUTE", 5)
CL_PER_HOUR = _int("COURTLISTENER_PER_HOUR", 50)
CL_PER_DAY = _int("COURTLISTENER_PER_DAY", 125)
CL_HIGHLIGHT = os.getenv("COURTLISTENER_HIGHLIGHT", "on")  # ask CourtListener for matching text snippets

# v1 scope: state supreme courts + intermediate appellate courts. These are CourtListener
# court IDs; if a search for a state comes back empty, check them against the court list.
JURISDICTION_COURTS: dict[str, list[str]] = {
    "California": ["cal", "calctapp"],
    "New York": ["ny", "nyappdiv"],
    "Texas": ["tex", "texapp"],
}

# ----------------------------------------------------------------------------------
# Tavily (optional: searches official state-law websites for statute text)
# ----------------------------------------------------------------------------------
TAVILY_API_KEY = _setting("TAVILY_API_KEY")
STATUTE_DOMAINS: dict[str, list[str]] = {
    "California": ["leginfo.legislature.ca.gov", "law.justia.com"],
    "New York": ["nysenate.gov", "law.justia.com"],
    "Texas": ["statutes.capitol.texas.gov", "law.justia.com"],
}

# ----------------------------------------------------------------------------------
# Groq (the LLM)
# ----------------------------------------------------------------------------------
GROQ_API_KEY = _setting("GROQ_API_KEY")

# Optional observability credentials. Streamlit Cloud exposes these through st.secrets,
# so tracing.py copies them into the environment only when initializing the SDK.
LANGFUSE_PUBLIC_KEY = _setting("LANGFUSE_PUBLIC_KEY")
LANGFUSE_SECRET_KEY = _setting("LANGFUSE_SECRET_KEY")
LANGFUSE_BASE_URL = _setting("LANGFUSE_BASE_URL")
LANGFUSE_HOST = _setting("LANGFUSE_HOST")
# Confirm the exact IDs in your Groq console - model names change over time.
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")        # writer + critic (quality)
GROQ_FAST_MODEL = os.getenv("GROQ_FAST_MODEL", "openai/gpt-oss-20b")  # planner + query writing
# Groq's free tier allows 8,000 tokens/minute PER MODEL, and counts the prompt PLUS the
# requested max output. We stay a little below the limit so estimates can be slightly off.
GROQ_TPM = _int("GROQ_TPM", 7600)
GROQ_RPM = _int("GROQ_RPM", 25)

# ----------------------------------------------------------------------------------
# Pipeline behaviour
# ----------------------------------------------------------------------------------
MAX_REVISIONS = _int("MAX_REVISIONS", 2)        # reflection-loop cap (protects your credits)
QUALITY_MIN_MEAN = _float("QUALITY_MIN_MEAN", 4.0)   # critic must average at least this (1-5)...
QUALITY_MIN_SCORE = _int("QUALITY_MIN_SCORE", 3)     # ...and no single score below this

# "Research depth" presets. Each CourtListener call is precious (5/min, 50/hour, 125/day),
# so depth is expressed in calls per jurisdiction:
#   queries  = number of case-law searches
#   fulltext = number of full opinions downloaded (for passage retrieval)
RESEARCH_DEPTHS: dict[str, dict[str, int]] = {
    "Light": {"queries": 1, "fulltext": 1},
    "Standard": {"queries": 2, "fulltext": 1},
    "Deep": {"queries": 2, "fulltext": 2},
}
DEFAULT_DEPTH = "Standard"

MAX_CASES_PER_JURISDICTION = 4
PASSAGES_PER_JURISDICTION = 3
PASSAGE_CHARS = 650              # size of each evidence passage shown to the writer
CHUNK_CHARS = 700                # size of chunks stored in the vector store
OPINION_MAX_CHARS = 40_000       # how much of a downloaded opinion we index
WRITER_MAX_TOKENS = 2000
SOURCES_TOKEN_BUDGET = 2400      # all evidence passages together must fit in this many (estimated) tokens

# Public demo protection
MAX_RUNS_PER_SESSION = _int("MAX_RUNS_PER_SESSION", 3)
