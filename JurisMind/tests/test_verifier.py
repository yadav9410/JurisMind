"""Offline tests for the verifier using a fake CourtListener client.
Run: python -m unittest discover -s tests -v
"""
import unittest

from jurismind.state import Citation, Evidence
from jurismind.verifier import name_matches, verify_draft, make_verifier_node

EDWARDS_URL = "https://www.courtlistener.com/opinion/123/edwards-v-arthur-andersen-llp/"


class FakeClient:
    """Returns canned Citation objects, like CourtListenerClient.lookup_citations."""
    def __init__(self, citations):
        self._citations = citations
        self.calls = 0

    def lookup_citations(self, text):
        self.calls += 1
        return [Citation(**vars(c)) for c in self._citations]  # fresh copies


def edwards(status="verified", url=EDWARDS_URL):
    return Citation(raw="44 Cal. 4th 937", status=status,
                    matched_url=url, matched_case_name="Edwards v. Arthur Andersen LLP")


EVIDENCE = [Evidence(evidence_id="cl-123", jurisdiction="California", source_type="case",
                     title="Edwards v. Arthur Andersen LLP", url=EDWARDS_URL, text="...",
                     citation="44 Cal. 4th 937")]


class VerifierTests(unittest.TestCase):
    def test_good_draft_passes(self):
        draft = "See Edwards v. Arthur Andersen LLP, 44 Cal. 4th 937 (2008)."
        r = verify_draft(draft, EVIDENCE, FakeClient([edwards()]))
        self.assertTrue(r.passed)
        self.assertEqual(r.feedback, "All citations verified.")

    def test_fabricated_citation_fails(self):
        fake = Citation(raw="999 Cal. 4th 123", status="not_found")
        draft = "Smith v. Imaginary Corp., 999 Cal. 4th 123 (2031)."
        r = verify_draft(draft, EVIDENCE, FakeClient([fake]))
        self.assertFalse(r.passed)
        self.assertIn("999 Cal. 4th 123", r.feedback)

    def test_real_citation_wrong_case_name_fails(self):
        draft = "See Smith v. Jones Holdings, 44 Cal. 4th 937 (2008)."
        c = edwards()
        r = verify_draft(draft, EVIDENCE, FakeClient([c]))
        self.assertFalse(r.passed)
        self.assertIn("name_mismatch", r.citations[0].flags)

    def test_real_case_not_in_evidence_fails(self):
        draft = "See Edwards v. Arthur Andersen LLP, 44 Cal. 4th 937 (2008)."
        r = verify_draft(draft, [], FakeClient([edwards()]))
        self.assertFalse(r.passed)
        self.assertIn("not_in_evidence", r.citations[0].flags)

    def test_url_citation_in_evidence_passes(self):
        draft = f"Samuelian-style case without a reporter cite: {EDWARDS_URL}"
        r = verify_draft(draft, EVIDENCE, FakeClient([]))
        self.assertTrue(r.passed)
        self.assertEqual(r.url_cites_checked, 1)

    def test_url_citation_not_in_evidence_fails(self):
        draft = "See https://www.courtlistener.com/opinion/999999/made-up/"
        r = verify_draft(draft, EVIDENCE, FakeClient([]))
        self.assertFalse(r.passed)

    def test_ambiguous_and_unchecked_are_never_passed(self):
        cites = [Citation(raw="5 U.S. 137", status="ambiguous"),
                 Citation(raw="10 F.3d 1", status="unchecked", detail="unexpected status 429")]
        r = verify_draft("5 U.S. 137; 10 F.3d 1", EVIDENCE, FakeClient(cites))
        self.assertFalse(r.passed)
        self.assertEqual(len(r.problems), 2)

    def test_empty_draft_skips_api_call(self):
        client = FakeClient([])
        r = verify_draft("   ", EVIDENCE, client)
        self.assertEqual(client.calls, 0)
        self.assertTrue(r.passed)

    def test_node_writes_state_fields(self):
        node = make_verifier_node(FakeClient([edwards()]))
        out = node({"draft": "Edwards v. Arthur Andersen LLP, 44 Cal. 4th 937", "sources": EVIDENCE})
        self.assertTrue(out["verification_passed"])
        self.assertEqual(len(out["citations"]), 1)

    def test_name_matching_ignores_suffixes(self):
        self.assertTrue(name_matches("See Edwards v. Arthur Andersen, ", "Edwards v. Arthur Andersen LLP"))
        self.assertFalse(name_matches("See Smith v. Jones, ", "Edwards v. Arthur Andersen LLP"))

    def test_short_form_name_is_accepted(self):
        self.assertTrue(name_matches("As held in Edwards, ", "Edwards v. Arthur Andersen LLP"))

    def test_wrong_name_on_second_occurrence_is_caught(self):
        draft = ("See Edwards v. Arthur Andersen LLP, 44 Cal. 4th 937 (2008). "
                 "Later, Smith v. Jones Holdings, 44 Cal. 4th 937 (2008).")
        r = verify_draft(draft, EVIDENCE, FakeClient([edwards()]))
        self.assertFalse(r.passed)
        self.assertIn("name_mismatch", r.citations[0].flags)

    # ---- checks added in the full pipeline version --------------------------------
    def test_unknown_evidence_tag_fails(self):
        labelled = [Evidence(evidence_id="cl-123", jurisdiction="California", source_type="case",
                             title="Edwards v. Arthur Andersen LLP", url=EDWARDS_URL, text="x", label="E1")]
        r = verify_draft("The rule is clear [E1]. Another claim [E9].", labelled, FakeClient([]))
        self.assertFalse(r.passed)
        self.assertTrue(any("[E9]" in p for p in r.problems))

    def test_valid_tags_pass(self):
        labelled = [Evidence(evidence_id="cl-123", jurisdiction="California", source_type="case",
                             title="Edwards", url=EDWARDS_URL, text="x", label="E1")]
        self.assertTrue(verify_draft("Rule [E1].", labelled, FakeClient([])).passed)

    def test_statute_number_must_appear_in_sources(self):
        ev = [Evidence(evidence_id="cl-1", jurisdiction="California", source_type="case", title="A v. B",
                       url="u", text="Business and Professions Code section 16600 voids restraints.")]
        ok = verify_draft("Under section 16600 the covenant fails.", ev, FakeClient([]))
        self.assertTrue(ok.passed)
        self.assertEqual(ok.citations[0].kind, "statute")
        bad = verify_draft("Under Labor Code section 925 the covenant fails.", ev, FakeClient([]))
        self.assertFalse(bad.passed)
        self.assertIn("925", bad.feedback)

    def test_short_section_numbers_are_ignored(self):
        r = verify_draft("See section 2 of the agreement.", [], FakeClient([]))
        self.assertTrue(r.passed)

    def test_statute_lists_are_all_checked(self):
        ev = [Evidence(evidence_id="cl-1", jurisdiction="California", source_type="case", title="A v. B",
                       url="u", text="sections 16600 and 16601 apply")]
        r = verify_draft("Sections 16600, 16601 and 16602 apply.", ev, FakeClient([]))
        self.assertFalse(r.passed)
        self.assertEqual([c.raw for c in r.citations if c.status == "not_found"], ["§ 16602"])

    def test_no_api_call_when_draft_has_no_citation_like_text(self):
        client = FakeClient([])
        verify_draft("The covenant is likely unenforceable under the cited authority.", EVIDENCE, client)
        self.assertEqual(client.calls, 0)

    def test_node_handles_budget_error_without_crashing(self):
        from jurismind.tools.courtlistener import CourtListenerBudgetError

        class Boom:
            def lookup_citations(self, text):
                raise CourtListenerBudgetError("hourly limit")
        node = make_verifier_node(Boom())
        out = node({"draft": "See 44 Cal. 4th 937.", "sources": EVIDENCE})
        self.assertTrue(out["verification_unavailable"])
        self.assertFalse(out["verification_passed"])
        self.assertEqual(out["writer_feedback"], "")
        self.assertIn("UNVERIFIED", out["warnings"][0])


if __name__ == "__main__":
    unittest.main()
