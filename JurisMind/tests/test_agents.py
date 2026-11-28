"""Unit tests for the individual agents and helpers (planner, researcher, writer, critic,
routing, memo + Word export, tracing)."""
import io
import unittest
from datetime import date

try:
    from helpers import GOOD_DRAFT, FakeCL, FakeLLM, case, make_deps, default_results
except ImportError:
    from tests.helpers import GOOD_DRAFT, FakeCL, FakeLLM, case, make_deps, default_results

from jurismind import routing
from jurismind.critic import parse_scores, passes_bar
from jurismind.llm import LLMError, PromptTooLarge
from jurismind.memo import (build_final_memo, citation_result_label, markdown_to_docx)
from jurismind.planner import match_jurisdiction, parse_plan
from jurismind.researcher import (fallback_queries, generate_queries, interleave, merge_hits, rank_cases,
                                  research_jurisdiction)
from jurismind.state import Citation, Evidence, ResearchTask
from jurismind.tools.courtlistener import CourtListenerBudgetError
from jurismind.tracing import Tracer, make_tracer
from jurismind.writer import build_writer_prompt, clean_markdown, make_writer_node

DEPTH = {"queries": 1, "fulltext": 1}


class PlannerTests(unittest.TestCase):
    def test_match_jurisdiction(self):
        allowed = ["California", "New York", "Texas"]
        self.assertEqual(match_jurisdiction("new york", allowed), "New York")
        self.assertEqual(match_jurisdiction("State of Texas", allowed), "Texas")
        self.assertIsNone(match_jurisdiction("Florida", allowed))
        self.assertIsNone(match_jurisdiction("", allowed))

    def test_parse_plan_always_gives_one_task_per_requested_jurisdiction(self):
        data = {"sub_issues": ["a", "b", "c", "d"],
                "tasks": [{"jurisdiction": "Texas", "focus": "ancillary rule"}, {"jurisdiction": "Florida", "focus": "x"}]}
        issues, tasks = parse_plan(data, ["California", "Texas"], "orig issue")
        self.assertEqual(issues, ["a", "b", "c"])                       # capped at 3
        self.assertEqual([t.jurisdiction for t in tasks], ["California", "Texas"])
        self.assertEqual(tasks[1].focus, "ancillary rule")
        self.assertEqual(tasks[0].focus, "")                            # missing -> empty, not a crash

    def test_parse_plan_survives_garbage(self):
        for bad in (None, {}, {"tasks": "nope", "sub_issues": 5}, {"tasks": [1, 2]}):
            issues, tasks = parse_plan(bad, ["California"], "the issue text")
            self.assertEqual(issues, ["the issue text"])
            self.assertEqual(len(tasks), 1)


class ResearcherTests(unittest.TestCase):
    def test_merge_and_rank_prefers_repeated_and_cited_cases(self):
        a = case(1, "California", "Alpha v. Beta", None, "u1", "t")
        a2 = case(9, "California", "Alpha v. Beta", "1 Cal. 1", "u9", "t")   # same title, has citation
        b = case(2, "California", "Gamma v. Delta", "2 Cal. 2", "u2", "t")
        hits = {}
        merge_hits(hits, [b, a])
        merge_hits(hits, [a2])
        ranked = rank_cases(hits)
        self.assertEqual([c.title for c in ranked], ["Alpha v. Beta", "Gamma v. Delta"])  # Alpha seen twice
        self.assertEqual(ranked[0].citation, "1 Cal. 1")                                   # citation version kept

    def test_interleave_spreads_across_cases(self):
        mk = lambda n: case(n, "California", f"C{n}", None, "u", "t")
        out = interleave([[mk(1), mk(2)], [mk(3)], [mk(4), mk(5)]], cap=4)
        self.assertEqual([e.title for e in out], ["C1", "C3", "C4", "C2"])

    def test_fallback_queries_use_issue_words(self):
        qs = fallback_queries(ResearchTask("Texas", ["Enforceability of employee non-compete covenants"]), 2)
        self.assertTrue(qs and "enforceability" in qs[0])

    def test_generate_queries_uses_llm_then_falls_back(self):
        task = ResearchTask("California", ["non-competes"], "section 16600")
        qs, statute, fb = generate_queries(FakeLLM([]), task, "matter", 2)
        self.assertFalse(fb)
        self.assertIn("section 16600", qs[0])

        class Broken(FakeLLM):
            def ask_json(self, *a, **k):
                raise LLMError("down")
        qs, _, fb = generate_queries(Broken([]), task, "matter", 2)
        self.assertTrue(fb and qs)

    def test_research_reads_full_text_and_returns_relevant_passages(self):
        deps = make_deps(FakeLLM([]), FakeCL())
        task = ResearchTask("California", ["employee non-compete"], "section 16600 restraint of trade")
        evidence, log, warnings = research_jurisdiction(task, "matter", DEPTH, deps)
        self.assertGreaterEqual(len(evidence), 1)
        self.assertTrue(all(e.evidence_id == "cl-4772471" for e in evidence))
        self.assertTrue(any("16600" in e.text for e in evidence))      # retrieved the relevant chunk, not the filler
        self.assertEqual(warnings, [])
        self.assertTrue(any("full text" in line for line in log))

    def test_research_falls_back_to_snippet_when_no_full_text(self):
        deps = make_deps(FakeLLM([]), FakeCL(texts={}))
        evidence, _, _ = research_jurisdiction(ResearchTask("California", ["x"], "y"), "m", DEPTH, deps)
        self.assertEqual(len(evidence), 1)
        self.assertIn("Section 16600", evidence[0].text)

    def test_research_survives_rate_limit_and_warns(self):
        class Limited(FakeCL):
            def search_opinions(self, *a, **k):
                raise CourtListenerBudgetError("hourly limit")
        evidence, log, warnings = research_jurisdiction(
            ResearchTask("Texas", ["x"], "y"), "m", DEPTH, make_deps(FakeLLM([]), Limited()))
        self.assertEqual(evidence, [])
        self.assertTrue(any("rate limit" in w for w in warnings))

    def test_snippets_that_are_too_short_are_not_evidence(self):
        short = {"Texas": [case(5, "Texas", "A v. B", "1 S.W. 1", "u", "too short", opinion_id=None)]}
        evidence, _, _ = research_jurisdiction(ResearchTask("Texas", ["x"], "y"), "m", DEPTH,
                                               make_deps(FakeLLM([]), FakeCL(results=short)))
        self.assertEqual(evidence, [])


class WriterTests(unittest.TestCase):
    def state(self, **extra):
        src = [Evidence("cl-1", "California", "case", "A v. B", "u", "passage text", "1 Cal. 1", "2020-01-01", "CA", None, "E1")]
        base = {"matter": "deal", "issues": "non-competes", "jurisdictions": ["California", "Texas"], "sources": src}
        base.update(extra)
        return base

    def test_prompt_lists_sources_and_missing_jurisdictions(self):
        prompt = build_writer_prompt(self.state(), "", "")
        self.assertIn("[E1] A v. B, 1 Cal. 1 (2020)", prompt)
        self.assertIn("NO SOURCES WERE RETRIEVED FOR: Texas", prompt)
        self.assertTrue(prompt.rstrip().endswith("Write the memo now."))

    def test_revision_prompt_contains_previous_draft_and_feedback(self):
        prompt = build_writer_prompt(self.state(), "Remove X", "old draft text")
        self.assertIn("PREVIOUS DRAFT:\nold draft text", prompt)
        self.assertIn("Remove X", prompt)

    def test_clean_markdown(self):
        self.assertEqual(clean_markdown("```markdown\n# Title\n\n## Q\nbody\n```"), "## Q\nbody")
        self.assertEqual(clean_markdown("## Q\nbody"), "## Q\nbody")

    def test_writer_retries_without_previous_draft_when_prompt_too_large(self):
        class Tight(FakeLLM):
            def ask(self, system, user, **kw):
                self.calls.append((kw["label"], user))
                if "PREVIOUS DRAFT" in user:
                    raise PromptTooLarge("too big")
                return "## Question Presented\nok"
        llm = Tight([])
        out = make_writer_node(llm)(self.state(writer_feedback="fix it", draft="old draft", revision_count=0))
        self.assertEqual(out["revision_count"], 1)
        self.assertEqual(len(llm.calls), 2)
        self.assertEqual(out["writer_feedback"], "")


class CriticAndRoutingTests(unittest.TestCase):
    def test_parse_scores_clamps_and_rejects(self):
        self.assertEqual(parse_scores({"completeness": 9, "legal_accuracy": "3", "feedback": "f"})["completeness"], 5)
        self.assertEqual(parse_scores({"completeness": 0, "legal_accuracy": 3})["completeness"], 1)
        self.assertIsNone(parse_scores({"completeness": "high", "legal_accuracy": 3}))
        self.assertIsNone(parse_scores(None))

    def test_passes_bar_needs_mean_and_floor(self):
        self.assertEqual(passes_bar({"a": 5, "b": 4, "c": 4}, 4.0, 3)[0], True)
        self.assertEqual(passes_bar({"a": 5, "b": 5, "c": 2}, 4.0, 3)[0], False)   # one score below the floor
        self.assertEqual(passes_bar({"a": 4, "b": 3, "c": 3}, 4.0, 3)[0], False)   # mean too low

    def test_routing(self):
        self.assertEqual(routing.route_after_collect({"sources": []}), "finalize")
        self.assertEqual(routing.route_after_collect({"sources": [1]}), "writer")
        base = {"max_revisions": 2, "revision_count": 0}
        self.assertEqual(routing.route_after_verifier({**base, "verification_passed": True}), "critic")
        self.assertEqual(routing.route_after_verifier({**base, "verification_passed": True, "use_critic": False}), "finalize")
        self.assertEqual(routing.route_after_verifier({**base, "verification_passed": False}), "writer")
        self.assertEqual(routing.route_after_verifier({**base, "revision_count": 2, "verification_passed": False}), "finalize")
        self.assertEqual(routing.route_after_verifier({**base, "verification_unavailable": True}), "finalize")
        self.assertEqual(routing.route_after_critic({**base, "critic_passed": False}), "writer")
        self.assertEqual(routing.route_after_critic({**base, "critic_passed": False, "revision_count": 2}), "finalize")
        self.assertEqual(routing.route_after_critic({**base, "critic_passed": True}), "finalize")

    def test_fan_out_has_one_payload_per_task(self):
        tasks = [ResearchTask("California"), ResearchTask("Texas")]
        payloads = routing.fan_out_payloads({"tasks": tasks, "matter": "m", "depth": DEPTH})
        self.assertEqual([p["task"].jurisdiction for p in payloads], ["California", "Texas"])


class MemoTests(unittest.TestCase):
    def memo(self, **kw):
        src = [Evidence("cl-1", "California", "case", "Ixchel v. Biogen", "https://x/1", "t", "9 Cal. 5th 1130",
                        "2020-08-03", "California Supreme Court", None, "E1")]
        args = dict(matter="Acquisition of a SaaS company\nsecond line", jurisdictions=["California"], draft=GOOD_DRAFT,
                    sources=src, citations=[Citation("9 Cal. 5th 1130", "verified", matched_case_name="Ixchel v. Biogen")],
                    audit=[{"claim": "Void by statute", "sources": [{"label": "E1", "title": "Ixchel v. Biogen"}]}],
                    warnings=[], status="verified", critic_mean=4.5, today=date(2026, 11, 28))
        args.update(kw)
        return build_final_memo(**args)

    def test_verified_memo_has_header_banner_and_appendices(self):
        md = self.memo()
        self.assertIn("**DATE:** November 28, 2026", md)
        self.assertIn("**RE:** Acquisition of a SaaS company", md)
        self.assertNotIn("second line", md)
        self.assertIn("Status: citations verified", md)
        self.assertIn("Quality score: 4.5/5", md)
        for heading in ("Appendix A", "Appendix B", "Appendix C", "## Limitations"):
            self.assertIn(heading, md)
        self.assertIn("| E1 | Ixchel v. Biogen | 9 Cal. 5th 1130 |", md)

    def test_needs_review_banner_lists_warnings(self):
        md = self.memo(status="needs_review", warnings=["Something failed"])
        self.assertIn("NEEDS REVIEW", md)
        self.assertIn("> - Something failed", md)

    def test_table_cells_are_escaped(self):
        c = Citation("a|b", "verified")
        md = self.memo(citations=[c])
        self.assertIn("| a/b |", md)

    def test_result_labels(self):
        self.assertEqual(citation_result_label(Citation("x", "verified")), "✅ verified")
        self.assertIn("name does not match", citation_result_label(Citation("x", "verified", flags=["name_mismatch"])))
        self.assertIn("not in any retrieved source", citation_result_label(Citation("§ 1", "not_found", kind="statute")))

    def test_docx_export_contains_headings_tables_and_bullets(self):
        from docx import Document
        data = markdown_to_docx(self.memo())
        self.assertTrue(data.startswith(b"PK"))                       # a .docx is a zip file
        doc = Document(io.BytesIO(data))
        headings = [p.text for p in doc.paragraphs if p.style.name.startswith("Heading")]
        self.assertIn("Legal Due-Diligence Memorandum", headings)
        self.assertIn("Appendix A: Citation Verification", headings)
        self.assertGreaterEqual(len(doc.tables), 4)                   # comparison + A + B + C
        self.assertTrue(any(p.style.name == "List Bullet" for p in doc.paragraphs))
        bold_runs = [r.text for p in doc.paragraphs for r in p.runs if r.bold]
        self.assertIn("TO:", bold_runs)


class TracingTests(unittest.TestCase):
    def test_disabled_without_keys(self):
        import os
        for k in ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY"):
            os.environ.pop(k, None)
        t = make_tracer()
        self.assertFalse(t.enabled)
        self.assertEqual(t.run_config("s"), {})
        self.assertIsNone(t.finish({"x": 1}))
        self.assertIn("keys not set", t.error)

    def test_enabled_tracer_adds_callbacks_scores_and_url(self):
        class Handler: last_trace_id = "abc123"
        class Client:
            def __init__(self): self.scores, self.flushed = [], False
            def create_score(self, **kw): self.scores.append(kw)
            def flush(self): self.flushed = True
            def get_trace_url(self, trace_id): return f"https://cloud.langfuse.com/trace/{trace_id}"
        client = Client()
        t = Tracer(handler=Handler(), client=client)
        cfg = t.run_config("sess1")
        self.assertEqual(len(cfg["callbacks"]), 1)
        self.assertEqual(cfg["metadata"]["langfuse_session_id"], "sess1")
        url = t.finish({"critic_mean": 4.5, "revisions": 1})
        self.assertEqual(url, "https://cloud.langfuse.com/trace/abc123")
        self.assertTrue(client.flushed)
        self.assertEqual({s["name"] for s in client.scores}, {"critic_mean", "revisions"})

    def test_langfuse_errors_never_propagate(self):
        class Handler: last_trace_id = "x"
        class Client:
            def create_score(self, **kw): raise RuntimeError("boom")
            def flush(self): raise RuntimeError("boom")
        t = Tracer(handler=Handler(), client=Client())
        self.assertIsNone(t.finish({"a": 1}))
        self.assertIn("Langfuse error", t.error)


if __name__ == "__main__":
    unittest.main()
