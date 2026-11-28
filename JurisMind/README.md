# ⚖️ JurisMind

**A multi-agent legal due-diligence memo writer with a deterministic citation verifier and full tracing.**

Lawyers have been sanctioned for filing briefs with hallucinated citations. JurisMind is built around that
problem: the LLM may only write from retrieved sources, and **plain code (no LLM)** then checks every citation
against a real legal database before the memo is released.

> *Draft output for attorney review. Not legal advice.* v1 scope: state appellate case law for
> **California, New York and Texas** (default example: non-compete enforceability).

## How it works

```
START → Planner → Researcher ×N (parallel, one per jurisdiction) → Collect → Writer → Verifier
                                                                      ▲          │ fail
                                                                      └──────────┤ (reflection loop, capped)
                                                                                 │ pass
                                                                  Writer ◄─ low ─┴→ Critic → Finalize → END
```

| Step | Type | What it does |
|---|---|---|
| **Planner** | LLM (fast model) | Splits the request into one research task per jurisdiction (LangGraph supervisor pattern). |
| **Researchers** | LLM + tools, parallel | Write targeted CourtListener queries, search, download key opinions, chunk them into a vector store (Chroma) and pull out the passages most relevant to the question. Optional: statute pages via Tavily. |
| **Collect** | code | Merges results, trims to the token budget, labels every passage `E1, E2, …`. |
| **Writer** | LLM (large model) | Drafts the memo. May cite **only** the labelled sources, with `[E#]` tags. |
| **Verifier** | **code, no LLM** | (1) every reporter citation exists in CourtListener, (2) its case name matches, (3) it came from the retrieved sources, (4) every `[E#]` tag is real, (5) every statute number appears in retrieved text. |
| **Critic** | LLM judge + metric | Scores completeness and legal accuracy (1-5, LLM) and citation coverage (measured by code). Pass/fail is decided by code from a written bar. |
| **Finalize** | code | Builds the memo: header, status banner, citation table, source list, **claim → source audit trail**, limitations. |

Failures loop back to the writer (max 2 revisions by default). If the loop cannot fix a problem, the memo is
released clearly marked **NEEDS REVIEW** with the failing citations listed - it never silently passes.

Every run is traced in **Langfuse** (each agent step, each LLM call, plus scores) and the memo itself carries a
claim-to-source audit trail, so a partner can see which source produced which claim.

## Quick start (Windows PowerShell; macOS/Linux commands in brackets)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1            # [source .venv/bin/activate]
pip install -r requirements.txt
copy .env.example .env                # [cp .env.example .env]   optional local CLI fallback
```

For local Streamlit runs, you can instead copy `.streamlit/secrets.toml.example` to
`.streamlit/secrets.toml` and fill in the keys. That real `secrets.toml` file is ignored by Git.
Python **3.11+** is required (3.12 recommended).

### Keys you need

| Key | Where to get it | Required? |
|---|---|---|
| `GROQ_API_KEY` | console.groq.com → API Keys | yes |
| `COURTLISTENER_TOKEN` | courtlistener.com → your profile → API token | yes |
| `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY` / `LANGFUSE_BASE_URL` | your Langfuse project settings (use the region URL of your project) | recommended |
| `TAVILY_API_KEY` | tavily.com (free tier) | optional (statute search) |

### Check that everything works (cheapest checks first)

```powershell
python -m unittest discover -s tests -v                 # offline, no keys, no API usage
python -m unittest tests.test_integration_optional -v   # runs the REAL LangGraph graph with fakes (no API usage)
python -m scripts.check_groq                            # your Groq key + the model IDs (2 tiny calls)
python -m scripts.smoke_test                            # CourtListener token (2 API calls)
python -m scripts.inspect_search --fulltext             # the raw shape of search results (2 API calls)
python -m scripts.run_cli --depth Light --revisions 1 --no-critic   # a small full run
streamlit run app.py                                    # the web app
```

## Free-tier budget (important!)

JurisMind is designed to run on free API tiers, which are small. The defaults respect them:

| Resource | Free limit (check your own account) | How JurisMind copes |
|---|---|---|
| CourtListener API | 5 calls/minute, 50/hour, 125/day (default for new accounts) | A rate limiter sleeps through the per-minute limit and stops with a clear message on the hourly/daily limit; every response is cached on disk; **Research depth** presets (Light / Standard / Deep) cap calls per jurisdiction. |
| Groq `openai/gpt-oss-120b` | 8,000 tokens/minute, 200,000/day per model; a request is rejected if prompt + max output exceeds the per-minute limit | A token-budget limiter, prompts sized to fit, a small second model (`gpt-oss-20b`) for planning/queries (its own per-minute budget), polite retries on 429. |
| Tavily | small monthly credit allowance | Optional; 1 search per jurisdiction. |

A full "Standard" run is roughly 10-12 CourtListener calls and takes a few minutes. Because quotas are small,
the public demo should show a **saved example run** (see Deployment) and limit live runs per visitor.

## Deployment (Streamlit Community Cloud)

1. Make sure `.env` and `.cache/` are **not** committed (`.gitignore` already excludes them).
2. After everything works locally, run `pip freeze` and pin the versions of the packages in `requirements.txt`.
3. Optional but recommended: set `JURISMIND_ALLOW_SAVE=1` in `.env`, run the example locally, click
   **"Save this run as the demo example"** in *Run details*, and commit `examples/demo_result.json`.
   The live app then shows a **"View saved example run"** button that costs no API quota.
4. Push to GitHub. On share.streamlit.io choose **Create app** → your repo → branch `main` → main file `app.py`.
5. Under **Advanced settings** choose Python 3.12. After deployment, open **App → Settings → Secrets** and paste the TOML below (you can also use `.streamlit/secrets.toml.example` as a template):
   ```toml
   GROQ_API_KEY = "gsk_..."
   COURTLISTENER_TOKEN = "..."
   LANGFUSE_PUBLIC_KEY = "pk-lf-..."
   LANGFUSE_SECRET_KEY = "sk-lf-..."
   LANGFUSE_BASE_URL = "https://cloud.langfuse.com"
   TAVILY_API_KEY = "" # optional
   ```
   The app reads credentials directly from `st.secrets`; no API-key fields are shown to visitors. Keep real keys out of GitHub. The `.streamlit/secrets.toml` path is ignored by `.gitignore`.
6. Deploy. Free apps sleep when idle: open the link once before sharing it.

Protections built into the app: one live run at a time across all visitors and a per-session live-run limit
(`MAX_RUNS_PER_SESSION`, default 3). API credentials are managed centrally by the app owner through Streamlit Secrets.

## Project structure

```
app.py                      Streamlit UI (no business logic)
jurismind/
  config.py                 all settings in one place
  state.py                  data models + the LangGraph state (the shared "whiteboard")
  graph.py                  wires the agents together (LangGraph)
  routing.py                the graph's decisions as plain functions
  planner.py researcher.py writer.py critic.py   the LLM agents
  verifier.py               deterministic citation checks (no LLM)
  sources.py audit.py       evidence labelling/trimming; [E#] tags, coverage, audit trail
  memo.py                   final memo assembly + Word export
  llm.py ratelimit.py       Groq wrapper (token budget, retries) and the rate limiter
  store.py                  vector store (Chroma, with keyword fallback)
  tracing.py                Langfuse (optional)
  pipeline.py               builds dependencies, runs the graph, returns a UI-ready result
  tools/courtlistener.py tools/tavily.py   API clients
scripts/                    check_groq, smoke_test, verify_demo, inspect_search, run_cli
tests/                      offline tests (+ optional integration tests)
examples/                   saved demo run for the deployed app
```

## Design decisions (good interview talking points)

- **Verification is code, not an LLM.** A model checking its own citations can hallucinate the check. The verifier
  is deterministic and has five independent checks; the critic only runs after it passes.
- **Evidence-tag protocol.** The writer can only cite numbered sources (`[E3]`). Tags are plain text, so the
  audit trail, the "is every claim sourced?" metric and the tag check are all computed without an LLM.
- **Hybrid judge.** Completeness and legal accuracy need judgement (LLM); citation coverage is measurable, so it
  is computed. The pass/fail decision is made by code from a stated bar.
- **Bounded loops and graceful degradation.** The reflection loop is capped; API-limit errors finalize the memo
  with a warning instead of looping; a flaky planner/critic falls back to defaults; Chroma falls back to keyword search.
- **Engineering for scarce quotas.** Rate limiters, disk caching, token budgeting, two model sizes, a saved demo.

## Limitations

- Case law only from CourtListener's state supreme/appellate courts for CA, NY, TX. No federal law, no trial courts.
- Statutes are checked only for *presence in retrieved text*, not independently verified.
- No citator: overruled or limited cases are not detected. Recent legislative changes may be missed.
- The case-name check is a word-overlap heuristic. Passages are excerpts; read the full opinion before relying on it.
- Court IDs and some API details come from documentation: if a jurisdiction returns nothing, check the IDs in `config.py`.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `401` from CourtListener | Token wrong, or header scheme: it must be `Token <key>` (the client does this). |
| "rate limit reached" messages | You hit a free-tier limit. Wait, lower the research depth, or use cached examples. |
| `Request too large` / "no room for an answer" | A prompt exceeded Groq's per-minute budget: use depth Light, or raise `GROQ_TPM` only if your plan allows it. |
| Empty results for a state | Check `JURISDICTION_COURTS` IDs; run `python -m scripts.inspect_search`. |
| Chroma install/runtime errors | Delete `chromadb` from `requirements.txt`; the keyword fallback is used automatically. |
| No Langfuse trace | Check keys and that `LANGFUSE_BASE_URL` matches your project's region. |
| Model not found | Run `python -m scripts.check_groq` and set `GROQ_MODEL` / `GROQ_FAST_MODEL` in `.env`. |
