"""Regression tests for the bugs found in the first real run. Each test is named after the bug."""
import ast
import re
import unittest
from pathlib import Path

try:
    from helpers import (GOOD_DRAFT, LONG_OPINION, SNIPPET, FakeCL, FakeLLM, PlainGraph, case, default_results,
                         make_deps)
except ImportError:
    from tests.helpers import (GOOD_DRAFT, LONG_OPINION, SNIPPET, FakeCL, FakeLLM, PlainGraph, case,
                               default_results, make_deps)

from jurismind.audit import coverage_ratio, coverage_score, extract_tags, normalize_tags
from jurismind.pipeline import JurisMindPipeline, StoreFactory
from jurismind.planner import parse_plan
from jurismind.relevance import clean_terms, is_relevant, looks_like_statute, squash
from jurismind.researcher import research_jurisdiction, sanitize_query
from jurismind.state import Evidence, ResearchTask
from jurismind.store import PassageStore
from jurismind.tracing import Tracer
from jurismind.writer import clean_markdown

ROOT = Path(__file__).resolve().parent.parent
DEPTH = {"queries": 1, "fulltext": 1}
JURS = ["California", "New York", "Texas"]
FULLWIDTH_DRAFT = re.sub(r"\[(E\d+)\]", r"【\1】", GOOD_DRAFT)


def run(llm, cl=None, **kw):
    deps = make_deps(llm, cl)
    factory = StoreFactory(lambda: PassageStore(use_chroma=False))
    deps.store_factory = factory
    pipe = JurisMindPipeline(deps, factory, tracer=Tracer(error="off"), graph_factory=PlainGraph)
    return pipe.run(matter="Acquisition of a SaaS company.", jurisdictions=JURS, issues="Non-compete enforceability.", **kw)


class FullWidthTagBug(unittest.TestCase):
    """gpt-oss wrote 【E1】 instead of [E1]: 0% of claims looked tagged, the critic failed every draft,
    and three revisions were wasted."""

    def test_normalize_tags_variants(self):
        self.assertEqual(normalize_tags("a【E1】 b【E2, E3】 c[E4†L5-L9] d［E5］ e[E6; E7]"),
                         "a[E1] b[E2, E3] c[E4] d[E5] e[E6, E7]")

    def test_extract_and_coverage_see_through_fullwidth_brackets(self):
        self.assertEqual(extract_tags("x【E1】y【E2†L1】"), ["E1", "E2"])
        self.assertEqual(coverage_ratio(FULLWIDTH_DRAFT), coverage_ratio(GOOD_DRAFT))
        self.assertEqual(coverage_score(coverage_ratio(FULLWIDTH_DRAFT)), 5)

    def test_writer_output_is_normalised(self):
        self.assertEqual(clean_markdown("## A\nClaim【E1】."), "## A\nClaim[E1].")

    def test_full_pipeline_passes_with_fullwidth_tags(self):
        result = run(FakeLLM([FULLWIDTH_DRAFT]))
        self.assertEqual(result["status"], "verified")
        self.assertEqual(result["revisions"], 0)                      # no wasted revisions
        self.assertEqual(result["scores"]["citation_coverage"], 5)
        self.assertGreaterEqual(len(result["audit"]), 8)              # audit trail is no longer empty
        self.assertIn("| yes |", result["memo_md"])                   # Appendix B marks cited sources


class MarkTagsInTitles(unittest.TestCase):
    def test_highlight_markup_is_stripped_from_titles(self):
        import tempfile
        from jurismind.ratelimit import RateLimiter
        from jurismind.tools.courtlistener import CourtListenerClient

        class Resp:
            ok, status_code, headers, text = True, 200, {}, ""
            def json(self):
                return {"results": [{"cluster_id": 1, "caseName": "AVL <mark>Test</mark> Systems v. Hensel Phelps",
                                     "absolute_url": "/o/1/", "citation": ["1 <mark>Cal</mark>. 1"],
                                     "court": "California <mark>Court</mark> of Appeal", "opinions": [{"id": 5, "snippet": "x"}]}]}

        class Session:
            def request(self, *a, **k): return Resp()
        with tempfile.TemporaryDirectory() as tmp:
            client = CourtListenerClient(token="t", cache_dir=Path(tmp), limiter=RateLimiter([]), session=Session())
            ev = client.search_opinions("q", "California")[0]
        self.assertEqual(ev.title, "AVL Test Systems v. Hensel Phelps")
        self.assertEqual(ev.citation, "1 Cal. 1")
        self.assertEqual(ev.court, "California Court of Appeal")


class StripHtml(unittest.TestCase):
    def test_inline_tags_leave_no_gap_but_block_tags_do(self):
        from jurismind.textutil import strip_html
        self.assertEqual(strip_html("9 <mark>Cal</mark>. 5th 1130"), "9 Cal. 5th 1130")
        self.assertEqual(strip_html("non-<em>compete</em> clause"), "non-compete clause")
        self.assertEqual(strip_html("<p>Hello</p><p>World</p>"), "Hello World")
        self.assertEqual(strip_html("see <a href='/o/1/'>Edwards</a>, 44 Cal.4th"), "see Edwards, 44 Cal.4th")


class QuerySanitising(unittest.TestCase):
    """The model wrote 'non\u2011compete' with a NON-BREAKING hyphen and put state names in the query."""

    def test_unicode_hyphens_become_ascii(self):
        self.assertEqual(sanitize_query("non\u2011compete \u201ccovenant\u201d", ""), 'non-compete "covenant"')

    def test_state_name_and_section_sign_are_removed(self):
        self.assertEqual(sanitize_query("Texas non-compete \u00a7 15.50", "Texas"), "non-compete 15.50")
        self.assertEqual(sanitize_query("california BPC \u00a716600", "California"), "BPC 16600")

    def test_unbalanced_quotes_and_dangling_operators(self):
        self.assertEqual(sanitize_query('"restraint of trade OR noncompete', ""), "restraint of trade OR noncompete")
        self.assertEqual(sanitize_query('noncompete OR', ""), "noncompete")
        self.assertEqual(sanitize_query('"" noncompete', ""), "noncompete")

    def test_length_is_limited(self):
        self.assertLessEqual(len(sanitize_query("word " * 100, "")), 120)

    def test_generated_queries_are_cleaned_before_searching(self):
        class Spy(FakeCL):
            def search_opinions(self, query, jurisdiction, **kw):
                self.seen = query
                return super().search_opinions(query, jurisdiction, **kw)
        class Messy(FakeLLM):
            def ask_json(self, system, user, **kw):
                if kw["label"].startswith("queries"):
                    return {"case_queries": ["Texas \u201cnon\u2011compete\u201d \u00a7 15.50"], "statute_query": ""}
                return super().ask_json(system, user, **kw)
        cl = Spy()
        research_jurisdiction(ResearchTask("Texas", ["x"], "y"), "m", DEPTH, make_deps(Messy([]), cl))
        self.assertEqual(cl.seen, '"non-compete" 15.50')


class RelevanceGate(unittest.TestCase):
    """'reasonable scope TEST' returned a construction case; 'Texas' returned State of Texas v. Harris County."""

    def test_squash_and_matching_ignore_punctuation_and_spaces(self):
        self.assertEqual(squash("Non-Compete"), "noncompete")
        self.assertTrue(is_relevant("an employee non compete agreement", ["non-compete"]))
        self.assertTrue(is_relevant("the NONCOMPETE clause", ["non-compete"]))
        self.assertFalse(is_relevant("a construction dispute about test systems", ["non-compete", "restraint of trade"]))

    def test_gate_is_off_without_usable_terms(self):
        self.assertTrue(is_relevant("anything at all", []))
        self.assertTrue(is_relevant("anything at all", ["a", "to"]))     # terms too short to be meaningful

    def test_clean_terms(self):
        self.assertEqual(clean_terms(["non-compete", "Non Compete", "ab", 5, "restraint of trade"]),
                         ["non-compete", "restraint of trade"])
        self.assertEqual(clean_terms("nope"), [])

    def test_statute_titles(self):
        self.assertTrue(looks_like_statute("Texas Business and Commerce Code Section 15.50 (2024)"))
        self.assertTrue(looks_like_statute("California Business and Professions Code \u00a7 16600"))
        self.assertFalse(looks_like_statute("1 before the new york state senate"))

    def test_planner_passes_topic_terms_to_every_task(self):
        data = {"sub_issues": ["a"], "topic_terms": ["non-compete", "covenant not to compete", "x"],
                "tasks": [{"jurisdiction": "Texas", "focus": "f"}]}
        _, tasks = parse_plan(data, ["California", "Texas"], "issue")
        self.assertEqual(tasks[0].anchors, ["non-compete", "covenant not to compete"])
        self.assertEqual(tasks[1].anchors, tasks[0].anchors)

    def anchored_task(self):
        return ResearchTask("California", ["employee non-compete"], "section 16600", anchors=["non-compete", "covenant not to compete"])

    def test_off_topic_snippet_is_dropped_and_topical_case_gets_the_full_text_call(self):
        off = case(222, "California", "AVL Test Systems v. Hensel Phelps Construction", "1 Cal. App. 5th 1", "u2",
                   "The parties disputed payment for testing services under a construction subcontract agreement "
                   "and whether the test systems met the contractual specifications at the project site.", opinion_id=222)
        good = default_results()["California"][0]
        cl = FakeCL(results={"California": [off, good]})
        evidence, log, _ = research_jurisdiction(self.anchored_task(), "m", DEPTH, make_deps(FakeLLM([]), cl))
        self.assertEqual({e.evidence_id for e in evidence}, {"cl-4772471"})
        self.assertEqual(cl.fetched, [111])                          # the topical case was downloaded, not AVL
        self.assertTrue(any("dropped 'AVL Test Systems" in l for l in log))

    def test_full_text_that_never_mentions_the_topic_is_dropped(self):
        off = case(222, "California", "AVL Test Systems v. Hensel Phelps", "1 Cal. 1", "u2", "x" * 10, opinion_id=222)
        cl = FakeCL(results={"California": [off]}, texts={222: "A construction dispute about payment. " * 60})
        evidence, log, _ = research_jurisdiction(self.anchored_task(), "m", DEPTH, make_deps(FakeLLM([]), cl))
        self.assertEqual(evidence, [])
        self.assertTrue(any("does not discuss the topic" in l for l in log))

    def test_no_topic_terms_means_nothing_is_filtered(self):
        evidence, _, _ = research_jurisdiction(ResearchTask("California", ["x"], "y"), "m", DEPTH,
                                               make_deps(FakeLLM([]), FakeCL()))
        self.assertGreaterEqual(len(evidence), 1)

    def test_statute_search_results_are_checked_too(self):
        class Statutes:
            enabled = True
            def search(self, q, j, max_results=1):
                return [Evidence("web-1", j, "statute", "1 before the new york state senate", "u", "minimum wage hearing " * 10),
                        ][:max_results]
        deps = make_deps(FakeLLM([]), FakeCL(results={"California": []}))
        deps.statutes = Statutes()
        class StatuteQueryLLM(FakeLLM):
            def ask_json(self, system, user, **kw):
                if kw["label"].startswith("queries"):
                    return {"case_queries": ["noncompete"], "statute_query": "California non-compete statute"}
                return super().ask_json(system, user, **kw)
        deps.llm = StatuteQueryLLM([])
        evidence, _, _ = research_jurisdiction(self.anchored_task(), "m", DEPTH, deps)
        self.assertEqual(evidence, [])                               # the hearing transcript was rejected

    def test_each_query_logs_its_result_count(self):
        _, log, _ = research_jurisdiction(ResearchTask("California", ["x"], "y"), "m", DEPTH, make_deps(FakeLLM([]), FakeCL()))
        self.assertTrue(any("-> 1 result(s)" in l for l in log))


class ResearchGapsAreNotCalledVerified(unittest.TestCase):
    """The memo said 'citations verified' although New York had no case law and no case was cited."""

    def test_statute_only_jurisdiction_makes_the_memo_needs_review(self):
        results = default_results()
        results["Texas"] = [Evidence("web-9", "Texas", "statute", "Texas Business and Commerce Code Section 15.50",
                                     "https://law.justia.com/x", "Section 15.50 covenants not to compete must be reasonable. " * 4)]
        draft = (GOOD_DRAFT
                 .replace("Marsh USA Inc. v. Cook, 354 S.W.3d 764 (2011) addresses reasonable covenants not to compete [E4].",
                          "Texas Business and Commerce Code section 15.50 governs covenants not to compete [E4].")
                 .replace("| Texas | Reasonableness test [E4] | Medium | Marsh [E4] |", "| Texas | Reasonableness test [E4] | Medium | Statute [E4] |"))
        result = run(FakeLLM([draft]), FakeCL(results=results))
        self.assertEqual(result["status"], "needs_review")
        self.assertTrue(any("Only statutory text" in w and "Texas" in w for w in result["warnings"]))
        self.assertTrue(any("no case law was retrieved for Texas" in w for w in result["warnings"]))
        self.assertIn("NEEDS REVIEW", result["memo_md"])

    def test_memo_that_cites_no_case_cannot_be_verified(self):
        draft = "## Short Answer\nThe covenant is probably unenforceable in at least some of these states."
        result = run(FakeLLM([draft]), use_critic=False)
        self.assertEqual(result["status"], "needs_review")
        self.assertTrue(any("cites no case law" in w for w in result["warnings"]))

    def test_complete_research_with_cited_cases_is_still_verified(self):
        self.assertEqual(run(FakeLLM([GOOD_DRAFT]))["status"], "verified")


class StreamlitMagicBug(unittest.TestCase):
    """`st.dataframe(...) if rows else st.caption(...)` on its own line made Streamlit print the whole
    DeltaGenerator documentation: Streamlit 'magic' displays any bare expression that is not a call."""

    def test_app_has_no_bare_non_call_expressions(self):
        tree = ast.parse((ROOT / "app.py").read_text(encoding="utf-8"))
        offenders = [(n.lineno, type(n.value).__name__) for n in ast.walk(tree)
                     if isinstance(n, ast.Expr) and not isinstance(n.value, (ast.Call, ast.Constant))]
        self.assertEqual(offenders, [])


if __name__ == "__main__":
    unittest.main()
