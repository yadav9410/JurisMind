"""End-to-end offline tests: the real agents + routing + result building, with fakes for the
LLM and CourtListener (and PlainGraph instead of LangGraph)."""
import unittest

try:
    from helpers import (BAD_DRAFT, GOOD_DRAFT, FakeCL, FakeLLM, PlainGraph, default_results, make_deps)
except ImportError:  # when run as `python -m unittest tests.test_pipeline`
    from tests.helpers import (BAD_DRAFT, GOOD_DRAFT, FakeCL, FakeLLM, PlainGraph, default_results, make_deps)

from jurismind.pipeline import JurisMindPipeline, StoreFactory, estimate_courtlistener_calls
from jurismind.store import PassageStore
from jurismind.tools.courtlistener import CourtListenerBudgetError
from jurismind.tracing import Tracer

MATTER = "Client is acquiring a SaaS company with employees in California, New York and Texas."
ISSUES = "Enforceability of employee non-compete clauses."
JURS = ["California", "New York", "Texas"]


def run(llm, cl=None, **kw):
    deps = make_deps(llm, cl)
    factory = StoreFactory(lambda: PassageStore(use_chroma=False))
    deps.store_factory = factory
    pipeline = JurisMindPipeline(deps, factory, tracer=Tracer(error="off"), graph_factory=PlainGraph)
    lines = []
    result = pipeline.run(matter=MATTER, jurisdictions=JURS, issues=ISSUES, on_log=lines.append, **kw)
    return result, lines, llm, deps.courtlistener


class PipelineTests(unittest.TestCase):
    def test_happy_path_is_verified_with_audit_trail(self):
        result, lines, llm, cl = run(FakeLLM([GOOD_DRAFT]))
        self.assertEqual(result["status"], "verified")
        self.assertEqual(result["revisions"], 0)
        self.assertEqual(llm.count("writer"), 1)
        self.assertEqual(llm.count("critic"), 1)
        self.assertTrue(all(c["status"] == "verified" and not c["flags"] for c in result["citations"]))
        kinds = {c["kind"] for c in result["citations"]}
        self.assertEqual(kinds, {"case", "statute"})          # reporter cites + "section 16600" grounded
        self.assertEqual([s["label"] for s in result["sources"]][:1], ["E1"])
        self.assertGreaterEqual(len(result["audit"]), 8)
        self.assertIn("Appendix A", result["memo_md"])
        self.assertIn("Status: citations verified", result["memo_md"])
        self.assertTrue(any(line.startswith("Planner:") for line in lines))
        self.assertTrue(any(line.startswith("Verifier:") for line in lines))
        self.assertEqual(result["tokens"], 4321)

    def test_planner_maps_loose_jurisdiction_names(self):
        result, lines, *_ = run(FakeLLM([GOOD_DRAFT]))
        self.assertEqual(result["jurisdictions"], JURS)
        self.assertTrue(any("new york" in l.lower() for l in lines if l.startswith("New York")))

    def test_fabricated_citation_triggers_one_revision_that_fixes_it(self):
        llm = FakeLLM([BAD_DRAFT, GOOD_DRAFT])
        result, lines, llm, _ = run(llm)
        self.assertEqual(result["status"], "verified")
        self.assertEqual(result["revisions"], 1)
        second_writer_prompt = [u for label, u in llm.calls if label.startswith("writer")][1]
        self.assertIn("PROBLEMS TO FIX", second_writer_prompt)
        self.assertIn("999 Cal. 4th 123", second_writer_prompt)
        self.assertIn("PREVIOUS DRAFT", second_writer_prompt)
        self.assertTrue(any("problem(s) found" in l for l in lines))

    def test_unfixable_draft_stops_at_revision_cap_and_is_flagged(self):
        result, _, llm, _ = run(FakeLLM([BAD_DRAFT]), max_revisions=2)
        self.assertEqual(result["status"], "needs_review")
        self.assertEqual(result["revisions"], 2)
        self.assertEqual(llm.count("writer"), 3)           # first draft + 2 revisions, then stop
        self.assertEqual(llm.count("critic"), 0)           # never judge a draft with fake citations
        self.assertTrue(any("still failed" in w for w in result["warnings"]))
        self.assertIn("NEEDS REVIEW", result["memo_md"])
        self.assertTrue(any(c["status"] == "not_found" for c in result["citations"]))

    def test_zero_revisions_means_one_draft_only(self):
        result, _, llm, _ = run(FakeLLM([BAD_DRAFT]), max_revisions=0)
        self.assertEqual(llm.count("writer"), 1)
        self.assertEqual(result["status"], "needs_review")

    def test_no_sources_never_calls_the_writer(self):
        result, _, llm, _ = run(FakeLLM([GOOD_DRAFT]), FakeCL(results={}))
        self.assertEqual(result["status"], "no_sources")
        self.assertEqual(llm.count("writer"), 0)
        self.assertIn("no memo drafted", result["memo_md"])
        self.assertTrue(any("No authority could be retrieved for California" in w for w in result["warnings"]))

    def test_partial_sources_warns_but_still_drafts(self):
        results = default_results()
        results["Texas"] = []
        no_texas = (GOOD_DRAFT
                    .replace("Marsh USA Inc. v. Cook, 354 S.W.3d 764 (2011) addresses reasonable covenants not to compete [E4].",
                             "No authority retrieved.")
                    .replace("Texas enforces reasonable covenants that are ancillary to an enforceable agreement [E4].",
                             "No authority retrieved for Texas.")
                    .replace("| Texas | Reasonableness test [E4] | Medium | Marsh [E4] |", "| Texas | No authority retrieved | Unknown | None |")
                    .replace("- Confirm Texas covenants are ancillary to an otherwise enforceable agreement [E4].",
                             "- Research Texas law further before relying on this memo."))
        self.assertNotIn("[E4]", no_texas)
        result, _, llm, _ = run(FakeLLM([no_texas]), FakeCL(results=results))
        self.assertTrue(any("Texas" in w for w in result["warnings"]))
        self.assertEqual(llm.count("writer"), 1)
        self.assertIn("NO SOURCES WERE RETRIEVED FOR: Texas", [u for l, u in llm.calls if l.startswith("writer")][0])

    def test_verification_unavailable_finalizes_with_unverified_warning(self):
        cl = FakeCL(lookup_error=CourtListenerBudgetError("hourly limit"))
        result, _, llm, _ = run(FakeLLM([GOOD_DRAFT]), cl)
        self.assertEqual(result["status"], "needs_review")
        self.assertEqual(llm.count("writer"), 1)            # a rewrite cannot fix an API limit
        self.assertTrue(any("UNVERIFIED" in w for w in result["warnings"]))

    def test_low_critic_score_triggers_revision_then_passes(self):
        low = {"completeness": 2, "legal_accuracy": 3, "feedback": "Cover Texas more fully.", "unsupported_claims": []}
        high = {"completeness": 5, "legal_accuracy": 5, "feedback": "", "unsupported_claims": []}
        result, _, llm, _ = run(FakeLLM([GOOD_DRAFT], critic=[low, high]))
        self.assertEqual(result["revisions"], 1)
        self.assertEqual(result["status"], "verified")
        self.assertEqual(llm.count("critic"), 2)
        self.assertIn("Cover Texas more fully.", [u for l, u in llm.calls if l.startswith("writer")][1])

    def test_persistently_low_critic_ends_as_needs_review(self):
        low = {"completeness": 2, "legal_accuracy": 2, "feedback": "Weak.", "unsupported_claims": []}
        result, _, llm, _ = run(FakeLLM([GOOD_DRAFT], critic=[low]), max_revisions=1)
        self.assertEqual(result["status"], "needs_review")
        self.assertTrue(any("quality bar" in w for w in result["warnings"]))

    def test_critic_can_be_switched_off(self):
        result, _, llm, _ = run(FakeLLM([GOOD_DRAFT]), use_critic=False)
        self.assertEqual(llm.count("critic"), 0)
        self.assertEqual(result["status"], "verified")

    def test_planner_failure_falls_back_to_default_plan(self):
        result, lines, llm, _ = run(FakeLLM([GOOD_DRAFT], fail_planner=True))
        self.assertEqual(result["status"], "verified")
        self.assertTrue(any("default plan" in l for l in lines))

    def test_estimate_courtlistener_calls(self):
        self.assertEqual(estimate_courtlistener_calls(3, {"queries": 2, "fulltext": 1}, 2), (10, 12))
        self.assertEqual(estimate_courtlistener_calls(1, {"queries": 1, "fulltext": 1}, 0), (3, 3))


class LangGraphContractTests(unittest.TestCase):
    """LangGraph raises errors we cannot trigger here (it is not installed), so we check its two
    main rules ourselves on every node update of a real run."""

    def collect_updates(self, drafts):
        deps = make_deps(FakeLLM(drafts), FakeCL())
        graph = PlainGraph(deps)
        state0 = {"matter": MATTER, "jurisdictions": JURS, "issues": ISSUES, "max_revisions": 2, "use_critic": True,
                  "depth": {"queries": 1, "fulltext": 1}, "revision_count": 0, "evidence": [], "log": [], "warnings": []}
        return [(node, update) for mode, chunk in graph.stream(state0) if mode == "updates"
                for node, update in chunk.items()]

    def test_every_returned_key_exists_in_the_state_schema(self):
        from typing import get_type_hints
        from jurismind.state import JurisMindState
        allowed = set(get_type_hints(JurisMindState, include_extras=True))
        for drafts in ([GOOD_DRAFT], [BAD_DRAFT, GOOD_DRAFT]):
            for node, update in self.collect_updates(drafts):
                self.assertLessEqual(set(update), allowed, f"node {node} returned unknown keys")

    def test_parallel_researchers_only_write_keys_with_reducers(self):
        from typing import get_args, get_type_hints, Annotated
        from jurismind.state import JurisMindState
        hints = get_type_hints(JurisMindState, include_extras=True)
        with_reducer = {k for k, v in hints.items() if hasattr(v, "__metadata__")}
        researcher_updates = [u for node, u in self.collect_updates([GOOD_DRAFT]) if node == "researcher"]
        self.assertEqual(len(researcher_updates), 3)
        for update in researcher_updates:
            self.assertLessEqual(set(update), with_reducer)

    def test_state_inputs_match_schema(self):
        from typing import get_type_hints
        from jurismind.state import JurisMindState
        allowed = set(get_type_hints(JurisMindState, include_extras=True))
        deps = make_deps(FakeLLM([GOOD_DRAFT]), FakeCL())
        seen = {}
        class Spy(PlainGraph):
            def stream(self, state0, config=None, stream_mode=None):
                seen.update(state0)
                yield from super().stream(state0, config, stream_mode)
        JurisMindPipeline(deps, None, tracer=Tracer(error="off"), graph_factory=Spy).run(
            matter=MATTER, jurisdictions=JURS, issues=ISSUES)
        self.assertLessEqual(set(seen), allowed)


if __name__ == "__main__":
    unittest.main()
