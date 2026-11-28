"""Look at the RAW shape of a CourtListener search result (1 API call; cached afterwards).

    python -m scripts.inspect_search              # search only
    python -m scripts.inspect_search --fulltext   # also download the first opinion (1 more call)

Why: the researcher relies on `snippet` text and opinion ids in the search results. If your
memos look thin, run this and check that snippets are long enough and opinion ids exist.
"""
import argparse

from jurismind import config
from jurismind.tools.courtlistener import CourtListenerClient


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fulltext", action="store_true")
    parser.add_argument("--query", default='"section 16600" "restraint of trade"')
    parser.add_argument("--court", default="cal calctapp", help='CourtListener court IDs, space separated, e.g. "ny nyappdiv"')
    args = parser.parse_args()

    client = CourtListenerClient()
    params = {"q": args.query, "type": "o", "order_by": "score desc", "court": args.court}
    if config.CL_HIGHLIGHT:
        params["highlight"] = config.CL_HIGHLIGHT
    payload = client._request("GET", "/search/", params=params)
    results = payload.get("results") or []
    print(f"{len(results)} results for {args.query}\n")
    if not results:
        return
    first = results[0]
    print("top-level keys of a result:", sorted(first.keys()))
    opinions = first.get("opinions") or []
    print("keys of its first opinion:", sorted(opinions[0].keys()) if opinions else "(no opinions list!)")
    print()
    for r in results[:5]:
        ops = r.get("opinions") or []
        snippet = (ops[0].get("snippet") or "") if ops else ""
        print(f"- {r.get('caseName')} | cite={r.get('citation')} | opinion_id={ops[0].get('id') if ops else None} "
              f"| snippet chars={len(snippet)}")
    if args.fulltext and (first.get("opinions") or []):
        oid = first["opinions"][0].get("id")
        text = client.get_opinion_text(oid, max_chars=config.OPINION_MAX_CHARS)
        print(f"\nfull text of opinion {oid}: {len(text)} characters")
        print(text[:300].replace("\n", " "), "...")
    print(f"\nnetwork calls this run: {client.network_calls} (cache hits: {client.cache_hits})")


if __name__ == "__main__":
    main()
