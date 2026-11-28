"""Run the WHOLE pipeline from the terminal (no web app). Great for debugging.

    python -m scripts.run_cli                      # the built-in non-compete example
    python -m scripts.run_cli --depth Light --revisions 1 --no-critic --out memo.md

Needs GROQ_API_KEY and COURTLISTENER_TOKEN in .env (Langfuse / Tavily are optional).
"""
import argparse
from pathlib import Path

from jurismind import config
from jurismind.examples import EXAMPLE_ISSUES, EXAMPLE_MATTER
from jurismind.pipeline import JurisMindPipeline, build_dependencies, estimate_courtlistener_calls
from jurismind.tracing import make_tracer


def main() -> None:
    parser = argparse.ArgumentParser(description="Run JurisMind from the command line.")
    parser.add_argument("--depth", default=config.DEFAULT_DEPTH, choices=list(config.RESEARCH_DEPTHS))
    parser.add_argument("--revisions", type=int, default=config.MAX_REVISIONS, help="max rewrite rounds")
    parser.add_argument("--jurisdictions", nargs="+", default=list(config.JURISDICTION_COURTS))
    parser.add_argument("--no-critic", action="store_true", help="skip the LLM quality judge")
    parser.add_argument("--no-trace", action="store_true", help="do not send a Langfuse trace")
    parser.add_argument("--matter", default=EXAMPLE_MATTER)
    parser.add_argument("--issues", default=EXAMPLE_ISSUES)
    parser.add_argument("--out", help="also save the memo to this Markdown file")
    args = parser.parse_args()

    low, high = estimate_courtlistener_calls(len(args.jurisdictions), config.RESEARCH_DEPTHS[args.depth], args.revisions)
    print(f"This run needs about {low}-{high} CourtListener calls (cached responses are free).\n")

    deps, factory = build_dependencies()
    pipeline = JurisMindPipeline(deps, factory, make_tracer(enabled=not args.no_trace))
    result = pipeline.run(
        matter=args.matter, jurisdictions=args.jurisdictions, issues=args.issues, depth_name=args.depth,
        max_revisions=args.revisions, use_critic=not args.no_critic, on_log=print)

    print("\n" + "=" * 80 + "\n")
    print(result["memo_md"])
    print("\n" + "=" * 80)
    print(f"status={result['status']}  revisions={result['revisions']}  time={result['elapsed_s']}s  "
          f"tokens={result['tokens']}  courtlistener_calls={result['cl_calls']} (+{result['cl_cache_hits']} cached)")
    print(f"vector store: {result['vector_backend']}")
    print(f"trace: {result['trace_url'] or result['trace_note']}")
    if args.out:
        Path(args.out).write_text(result["memo_md"], encoding="utf-8")
        print(f"memo saved to {args.out}")


if __name__ == "__main__":
    main()
