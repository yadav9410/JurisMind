"""Live check of your CourtListener token and the two endpoints JurisMind depends on.
Uses only 2 API calls (both cached, so a re-run costs nothing).

Run from the project root:  python -m scripts.smoke_test
"""
from jurismind.tools.courtlistener import CourtListenerClient

client = CourtListenerClient()

print("== 1. Opinion search: California non-competes ==")
results = client.search_opinions('"section 16600" "restraint of trade"', "California", max_results=5)
print(f"{len(results)} results")
for e in results:
    print(f"- {e.title} | {e.citation} | {e.date_filed} | {e.url}")

print("\n== 2. Citation lookup: one real case, one made-up ==")
sample = (
    "See Edwards v. Arthur Andersen LLP, 44 Cal. 4th 937 (2008). "
    "But see Smith v. Imaginary Corp., 999 Cal. 4th 123 (2031)."
)
for c in client.lookup_citations(sample):
    print(f"- {c.raw!r}: {c.status} {c.matched_case_name or ''} {c.detail or ''}")

print(f"\nNetwork calls used this run: {client.network_calls}")
