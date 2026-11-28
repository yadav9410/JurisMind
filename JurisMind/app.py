"""JurisMind - Streamlit web app (the 'front door' of the project).

This file only handles the screen: collecting the request, showing live progress, and
displaying the memo, the citation table and the audit trail. All the real work happens in
the `jurismind` package (see graph.py for how the agents are wired together).
"""
# --- Chroma needs a newer SQLite than some hosts (e.g. Streamlit Cloud) ship with. ---------------
# If the `pysqlite3-binary` package is installed (it is, on Linux - see requirements.txt),
# use it instead. This MUST happen before chromadb is imported anywhere.
import sys

try:
    __import__("pysqlite3")
    sys.modules["sqlite3"] = sys.modules.pop("pysqlite3")
except ImportError:
    pass

import json
import os
import threading
import traceback

import streamlit as st

from jurismind import config
from jurismind.examples import EXAMPLE_ISSUES, EXAMPLE_MATTER
from jurismind.llm import LLMError
from jurismind.memo import citation_result_label, markdown_to_docx
from jurismind.pipeline import JurisMindPipeline, build_dependencies, estimate_courtlistener_calls
from jurismind.ratelimit import make_courtlistener_limiter
from jurismind.tools.courtlistener import CourtListenerError
from jurismind.tracing import make_tracer

st.set_page_config(page_title="JurisMind · Legal Research", page_icon="⚖️", layout="wide")

# A restrained dark visual system: comfortable reading width, softer surfaces, and
# consistent rounded controls. The app remains fully native Streamlit.
st.markdown("""
<style>
  .stApp { background: radial-gradient(ellipse at 80% 0%, rgba(190, 64, 83, .10), transparent 34%), #111110; }
  .block-container { max-width: 1460px; padding-top: 2rem; padding-bottom: 4rem; }
  [data-testid="stSidebar"] { background: linear-gradient(180deg, #211f1e 0%, #191817 100%); border-right: 1px solid rgba(255,255,255,.08); }
  [data-testid="stSidebar"] .block-container { padding-top: 1.5rem; }
  h1, h2, h3 { letter-spacing: -.025em; }
  .jm-eyebrow { color: #e6a1aa; font-size: .72rem; font-weight: 750; letter-spacing: .16em; text-transform: uppercase; margin-bottom: .6rem; }
  .jm-hero { display: flex; align-items: center; gap: 1rem; margin: .1rem 0 .65rem; }
  .jm-brand-icon { display: grid; place-items: center; width: 3.55rem; height: 3.55rem; border-radius: 1.15rem; background: linear-gradient(145deg, rgba(224,79,97,.22), rgba(229,174,88,.16)); border: 1px solid rgba(238,164,145,.22); font-size: 2rem; }
  .jm-brand-title { font-size: clamp(2.15rem, 4vw, 3rem); font-weight: 800; line-height: 1; letter-spacing: -.055em; color: #f5f1ec; }
  .jm-subtitle { color: #aaa39e; font-size: .98rem; line-height: 1.65; max-width: 980px; margin: .4rem 0 1.2rem; }
  .jm-feature { height: 100%; min-height: 92px; padding: .9rem 1rem; border: 1px solid rgba(255,255,255,.09); border-radius: 14px; background: linear-gradient(145deg, rgba(255,255,255,.045), rgba(255,255,255,.018)); }
  .jm-feature-icon { font-size: 1.2rem; margin-bottom: .3rem; }
  .jm-feature-title { color: #f2ece7; font-weight: 700; font-size: .9rem; }
  .jm-feature-copy { color: #a9a29c; font-size: .77rem; line-height: 1.4; margin-top: .18rem; }
  div[data-testid="stAlert"] { border-radius: 13px; border: 1px solid rgba(255,255,255,.09); }
  div[data-testid="stTextArea"] textarea { border-radius: 11px; background: #242220; border-color: rgba(255,255,255,.13); line-height: 1.5; }
  div[data-testid="stMultiSelect"] > div > div, div[data-testid="stSelectbox"] > div > div { border-radius: 11px; }
  .stButton > button, .stDownloadButton > button, [data-testid="stLinkButton"] > a { border-radius: 10px; font-weight: 650; min-height: 2.65rem; transition: transform .15s ease, border-color .15s ease; }
  .stButton > button:hover, .stDownloadButton > button:hover { transform: translateY(-1px); }
  div[data-testid="stVerticalBlockBorderWrapper"] { border-radius: 16px; border-color: rgba(255,255,255,.10); background: rgba(255,255,255,.018); }
  .stTabs [data-baseweb="tab-list"] { gap: .4rem; }
  .stTabs [data-baseweb="tab"] { border-radius: 9px 9px 0 0; padding-left: 1rem; padding-right: 1rem; }
  [data-testid="stMetric"] { padding: .85rem; border: 1px solid rgba(255,255,255,.08); border-radius: 12px; background: rgba(255,255,255,.025); }
  @media (max-width: 700px) { .block-container { padding-top: 1.1rem; } .jm-subtitle { font-size: .9rem; } }
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------------
@st.cache_resource
def get_run_lock() -> threading.Lock:
    """One lock shared by ALL visitors: only one live run at a time, because CourtListener's
    free quota (5 calls/minute) cannot be shared by several runs at once."""
    return threading.Lock()


def load_demo():
    try:
        return json.loads(config.DEMO_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def friendly_error(exc: Exception) -> str:
    if isinstance(exc, LLMError):
        return f"The language model could not finish: {exc}"
    if isinstance(exc, CourtListenerError):
        return f"CourtListener problem: {exc}"
    return f"Unexpected error: {type(exc).__name__}: {exc}"


def load_example():
    st.session_state.matter = EXAMPLE_MATTER
    st.session_state.issues = EXAMPLE_ISSUES
    st.session_state.jurisdictions = list(config.JURISDICTION_COURTS)


# first visit: pre-fill the example so the app works in one click
st.session_state.setdefault("matter", EXAMPLE_MATTER)
st.session_state.setdefault("issues", EXAMPLE_ISSUES)
st.session_state.setdefault("jurisdictions", list(config.JURISDICTION_COURTS))
st.session_state.setdefault("runs", 0)
st.session_state.setdefault("result", None)
st.session_state.setdefault("result_source", "")

# ---------------------------------------------------------------------------------
# sidebar: focused workflow settings (credentials are managed in Streamlit secrets)
# ---------------------------------------------------------------------------------
with st.sidebar:
    st.markdown("<div class='jm-eyebrow'>WORKSPACE</div>", unsafe_allow_html=True)
    st.header("Settings")
    st.caption("Tune the research and review workflow for your next run.")
    st.divider()
    depths = list(config.RESEARCH_DEPTHS)
    depth_name = st.selectbox(
        "Research depth", depths, index=depths.index(config.DEFAULT_DEPTH),
        help="More depth retrieves more case law and uses more CourtListener quota.")
    max_revisions = st.slider(
        "Max revisions", 0, 3, config.MAX_REVISIONS,
        help="How many times the writer may revise after verification or quality feedback.")
    use_critic = st.toggle("Quality critic (LLM judge)", value=True,
                           help="Switch off for a faster, cheaper run. Citation verification always runs.")
    use_tracing = st.toggle("Langfuse tracing", value=True,
                            help="Record agent steps and model calls in your Langfuse project.")
    st.divider()
    st.caption("Settings apply to the next run. API credentials are managed securely by the app owner.")

# ---------------------------------------------------------------------------------
# main page: the request form
# ---------------------------------------------------------------------------------
st.markdown("<div class='jm-eyebrow'>AI-POWERED LEGAL RESEARCH WORKFLOW</div>", unsafe_allow_html=True)
st.markdown("""
<div class="jm-hero">
  <div class="jm-brand-icon">⚖️</div>
  <div class="jm-brand-title">JurisMind</div>
</div>
<div class="jm-subtitle">A multi-agent legal due-diligence workspace. Research jurisdictions in parallel, draft from cited evidence, and run every citation through deterministic verification before the memo is released.</div>
""", unsafe_allow_html=True)

feat_a, feat_b, feat_c = st.columns(3)
for column, icon, title, copy in [
    (feat_a, "⇄", "Parallel research", "Jurisdiction-specific case law research in one run."),
    (feat_b, "✓", "Code-based verification", "Citation checks that do not rely on another LLM."),
    (feat_c, "⌕", "Auditable output", "Source-linked claims, review notes and memo exports."),
]:
    column.markdown(
        f"<div class='jm-feature'><div class='jm-feature-icon'>{icon}</div>"
        f"<div class='jm-feature-title'>{title}</div><div class='jm-feature-copy'>{copy}</div></div>",
        unsafe_allow_html=True,
    )

st.info("Draft for attorney review · Not legal advice · v1 covers state appellate case law for California, New York and Texas.", icon="⚠️")

with st.expander("How JurisMind works"):
    st.markdown(
        "1. **Planner** (small LLM) splits the request into one research task per jurisdiction.\n"
        "2. **Researchers** (one per jurisdiction, in parallel) write targeted searches, query CourtListener, "
        "download key opinions and pull out the most relevant passages with a vector store (Chroma).\n"
        "3. **Writer** (large LLM) drafts the memo, citing only numbered sources like `[E3]`.\n"
        "4. **Verifier** (plain code, no LLM) checks every citation exists in CourtListener, matches its case name, "
        "and came from the retrieved sources; statute numbers must appear in the retrieved text.\n"
        "5. **Critic** (LLM judge + a measured citation-coverage score) decides if quality clears the bar.\n"
        "6. If anything fails, the draft goes **back to the writer** (capped), then the final memo is assembled "
        "with a citation table and a claim-to-source audit trail. Every step is traced in Langfuse.")

with st.container(border=True):
    st.markdown("### Start a due-diligence review")
    st.caption("Describe the transaction, select the jurisdictions, and define the legal questions to investigate.")
    st.text_area("Matter / deal context", key="matter", height=120,
                 placeholder="Describe the transaction, parties, relevant agreements and business context...")
    st.multiselect("Jurisdictions", options=list(config.JURISDICTION_COURTS), key="jurisdictions",
                   help="Select one or more supported jurisdictions.")
    st.text_area("Legal issues to analyse", key="issues", height=100,
                 placeholder="What legal questions should the research team answer?")

col_run, col_example, col_demo, _ = st.columns([1.2, 1, 1.45, 3])
run_clicked = col_run.button("Run JurisMind", type="primary", use_container_width=True)
col_example.button("Load example", on_click=load_example, use_container_width=True)
demo = load_demo()
demo_clicked = col_demo.button("View saved example run", use_container_width=True) if demo else False


# ---------------------------------------------------------------------------------
# running the pipeline
# ---------------------------------------------------------------------------------
def run_live() -> None:
    matter, issues = st.session_state.matter.strip(), st.session_state.issues.strip()
    jurisdictions = st.session_state.jurisdictions
    problems = []
    if not matter:
        problems.append("Please describe the matter.")
    if not issues:
        problems.append("Please describe the legal issues.")
    if not jurisdictions:
        problems.append("Pick at least one jurisdiction.")
    groq_key = config.GROQ_API_KEY
    cl_token = config.COURTLISTENER_TOKEN
    if not groq_key:
        problems.append("Groq is not configured. Add GROQ_API_KEY in your Streamlit app Secrets.")
    if not cl_token:
        problems.append("CourtListener is not configured. Add COURTLISTENER_TOKEN in your Streamlit app Secrets.")
    if st.session_state.runs >= config.MAX_RUNS_PER_SESSION:
        problems.append("This public demo is limited to a few live runs per browser session. "
                        "View the saved example run or start a new session later.")
    if problems:
        for p in problems:
            st.error(p)
        return

    depth = config.RESEARCH_DEPTHS[depth_name]
    low, high = estimate_courtlistener_calls(len(jurisdictions), depth, max_revisions)
    usage = {u["window"]: u for u in make_courtlistener_limiter(cl_token).usage()}
    left_hour = usage[3600]["limit"] - usage[3600]["used"]
    if left_hour < low:
        st.warning(f"This run needs about {low}-{high} CourtListener calls but you have roughly {left_hour:.0f} left "
                   "this hour. Cached results are free, otherwise the run may stop early with a warning.")

    lock = get_run_lock()
    if not lock.acquire(blocking=False):
        st.warning("Another run is in progress. CourtListener's free quota allows only one at a time - "
                   "please try again in a few minutes.")
        return
    try:
        with st.status("Running JurisMind… (a full run can take a few minutes on free API tiers)", expanded=True) as status:
            try:
                deps, factory = build_dependencies()
                pipeline = JurisMindPipeline(deps, factory, make_tracer(enabled=use_tracing))
                result = pipeline.run(
                    matter=matter, jurisdictions=jurisdictions, issues=issues, depth_name=depth_name,
                    max_revisions=max_revisions, use_critic=use_critic, on_log=lambda line: status.write(line))
            except Exception as exc:  # show a readable message instead of a crash
                status.update(label="Run failed", state="error")
                st.error(friendly_error(exc))
                with st.expander("Technical details"):
                    st.code(traceback.format_exc())
                return
            status.update(label=f"Finished in {result['elapsed_s']} s", state="complete", expanded=False)
        st.session_state.result = result
        st.session_state.result_source = "live"
        st.session_state.runs += 1
    finally:
        lock.release()


if run_clicked:
    run_live()
elif demo_clicked:
    st.session_state.result = demo
    st.session_state.result_source = "saved"


# ---------------------------------------------------------------------------------
# showing the result
# ---------------------------------------------------------------------------------
def render_result(result: dict) -> None:
    banner = {
        "verified": (st.success, "Citations verified"),
        "needs_review": (st.warning, "Needs review - some checks failed"),
        "no_sources": (st.error, "No memo drafted - no authority could be retrieved"),
    }.get(result.get("status"), (st.info, "Finished"))
    banner[0](banner[1] + ("  ·  (saved example run)" if st.session_state.result_source == "saved" else ""))
    for w in result.get("warnings", []):
        st.warning(w)

    tab_memo, tab_cites, tab_audit, tab_run = st.tabs(["📄 Memo", "🔎 Citations", "🧾 Audit trail", "⚙️ Run details"])

    with tab_memo:
        left, right, _ = st.columns([1, 1, 4])
        left.download_button("Download .md", result["memo_md"], file_name="jurismind_memo.md", mime="text/markdown")
        try:
            right.download_button(
                "Download .docx", markdown_to_docx(result["memo_md"]), file_name="jurismind_memo.docx",
                mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document")
        except ImportError:
            right.caption("Install python-docx for Word export.")
        st.markdown(result["memo_md"])

    with tab_cites:
        st.subheader("Citation checks")
        rows = [{"Citation": c["raw"], "Type": c["kind"], "Result": citation_result_label(_as_citation(c)),
                 "Matched case": c.get("matched_case_name") or "", "Link": c.get("matched_url") or ""}
                for c in result.get("citations", [])]
        st.dataframe(rows, hide_index=True) if rows else st.caption("No citations were detected in the draft.")
        st.subheader("Sources the writer was allowed to use")
        st.dataframe([{"Tag": s["label"], "Source": s["title"], "Citation": s.get("citation") or "none",
                       "Type": s["source_type"], "Jurisdiction": s["jurisdiction"], "Link": s["url"]}
                      for s in result.get("sources", [])], hide_index=True)

    with tab_audit:
        st.caption("Every tagged claim in the memo, with the source passage it rests on.")
        for i, row in enumerate(result.get("audit", []), 1):
            with st.expander(f"{i}. {row['claim'][:110]}"):
                for s in row["sources"]:
                    st.markdown(f"**[{s['label']}] {s['title']}**" + (f" - {s['citation']}" if s.get("citation") else ""))
                    if s.get("excerpt"):
                        st.caption(f"“{s['excerpt']}”")
                    if s.get("url"):
                        st.markdown(f"[Open source]({s['url']})")

    with tab_run:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Time", f"{result.get('elapsed_s', 0)} s")
        c2.metric("LLM tokens", f"{result.get('tokens', 0):,}")
        c3.metric("CourtListener calls", f"{result.get('cl_calls', 0)}",
                  help=f"plus {result.get('cl_cache_hits', 0)} answered from the local cache (free)")
        c4.metric("Revisions", result.get("revisions", 0))
        if result.get("scores"):
            st.write("**Critic scores (1-5):** " + ", ".join(f"{k.replace('_', ' ')} {v}" for k, v in result["scores"].items())
                     + f" → mean {result.get('critic_mean', 0):.1f}")
        st.write(f"**Vector store:** {result.get('vector_backend') or 'n/a'}")
        if result.get("trace_url"):
            st.link_button("Open this run's Langfuse trace", result["trace_url"])
        elif result.get("trace_note"):
            st.caption(f"Tracing: {result['trace_note']}")
        st.write("**Progress log**")
        st.code("\n".join(result.get("log", [])) or "(empty)", language=None)
        if os.getenv("JURISMIND_ALLOW_SAVE") == "1" and st.session_state.result_source == "live":
            if st.button("💾 Save this run as the demo example"):
                config.DEMO_FILE.parent.mkdir(parents=True, exist_ok=True)
                config.DEMO_FILE.write_text(json.dumps(result, indent=2), encoding="utf-8")
                st.success(f"Saved to {config.DEMO_FILE}. Commit this file so the deployed app can show it.")


def _as_citation(data: dict):
    """The saved result stores citations as plain dicts; rebuild one for the label helper."""
    from jurismind.state import Citation
    return Citation(**{k: v for k, v in data.items() if k in Citation.__dataclass_fields__})


if st.session_state.result:
    st.divider()
    render_result(st.session_state.result)
