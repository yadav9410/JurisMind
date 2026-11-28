"""Live demo of the verifier on a deliberately flawed draft.
Expected: Ixchel passes; Edwards is real but not in the retrieved evidence (unless the search
happened to return it); the Smith citation is not found; the Epstein name is attached to
Silguero's real citation.

Run from the project root:  python -m scripts.verify_demo
Uses about 2 API calls (the search is cached if you ran the same query in smoke_test).
"""
from jurismind.tools.courtlistener import CourtListenerClient
from jurismind.verifier import verify_draft

client = CourtListenerClient()
evidence = client.search_opinions('"section 16600" "restraint of trade"', "California", max_results=5)
print("Evidence retrieved:")
for e in evidence:
    print(f"- {e.evidence_id} | {e.title} | {e.citation}")

draft = (
    "California applies section 16600 strictly. "
    "Ixchel Pharma, LLC v. Biogen, Inc., 9 Cal. 5th 1130 (2020). "
    "Edwards v. Arthur Andersen LLP, 44 Cal. 4th 937 (2008). "
    "Smith v. Imaginary Corp., 999 Cal. 4th 123 (2031). "
    "Epstein v. Superior Court, 187 Cal. App. 4th 60 (2010)."
)

report = verify_draft(draft, evidence, client)
print(f"\nPASSED: {report.passed}")
for c in report.citations:
    print(f"- {c.raw}: {c.status} {c.flags} {c.matched_case_name or ''}")
print("\nFeedback the writer would receive:\n" + report.feedback)
print(f"\nNetwork calls used this run: {client.network_calls}")
