"""OPTIONAL integration tests. They are skipped automatically when the package is missing.

1. The REAL LangGraph graph (graph.py) running with fake LLM + fake CourtListener.
   Costs no API quota. This is the best way to confirm the LangGraph wiring on YOUR machine:
       python -m unittest tests.test_integration_optional -v
2. Real Chroma (vector database). Downloads a ~80 MB embedding model the first time, so it only
   runs if you ask for it:   set RUN_CHROMA_TEST=1   (PowerShell:  $env:RUN_CHROMA_TEST="1")
"""
import importlib.util
import os
import unittest

try:
    from helpers import BAD_DRAFT, GOOD_DRAFT, FakeCL, FakeLLM, make_deps
except ImportError:
    from tests.helpers import BAD_DRAFT, GOOD_DRAFT, FakeCL, FakeLLM, make_deps

from jurismind.pipeline import JurisMindPipeline, StoreFactory
from jurismind.store import Chunk, PassageStore
from jurismind.tracing import Tracer

HAS_LANGGRAPH = importlib.util.find_spec("langgraph") is not None


@unittest.skipUnless(HAS_LANGGRAPH, "langgraph is not installed")
class RealLangGraphTests(unittest.TestCase):
    def run_graph(self, drafts, **kw):
        llm = FakeLLM(drafts)
        deps = make_deps(llm, FakeCL())
        factory = StoreFactory(lambda: PassageStore(use_chroma=False))
        deps.store_factory = factory
        pipeline = JurisMindPipeline(deps, factory, tracer=Tracer(error="off"))   # default = real LangGraph
        lines = []
        result = pipeline.run(matter="Acquisition of a SaaS company.", jurisdictions=["California", "New York", "Texas"],
                              issues="Non-compete enforceability.", on_log=lines.append, **kw)
        return result, lines, llm

    def test_happy_path_through_real_graph(self):
        result, lines, llm = self.run_graph([GOOD_DRAFT])
        self.assertEqual(result["status"], "verified")
        self.assertEqual(result["revisions"], 0)
        researcher_lines = [l for l in lines if "CourtListener" in l and "searching" in l]
        self.assertEqual(len(researcher_lines), 3)           # all three researchers ran (in parallel)
        self.assertEqual(llm.count("writer"), 1)

    def test_reflection_loop_through_real_graph(self):
        result, _, llm = self.run_graph([BAD_DRAFT, GOOD_DRAFT])
        self.assertEqual(result["status"], "verified")
        self.assertEqual(result["revisions"], 1)
        self.assertEqual(llm.count("writer"), 2)

    def test_revision_cap_through_real_graph(self):
        result, _, llm = self.run_graph([BAD_DRAFT], max_revisions=1)
        self.assertEqual(result["status"], "needs_review")
        self.assertEqual(llm.count("writer"), 2)


@unittest.skipUnless(os.getenv("RUN_CHROMA_TEST") == "1", "set RUN_CHROMA_TEST=1 to test real Chroma")
class RealChromaTests(unittest.TestCase):
    def test_chroma_backend_ranks_the_relevant_chunk_first(self):
        store = PassageStore(use_chroma=True)
        self.assertEqual(store.backend, "chroma", store.backend_note)
        store.add([Chunk("The parties disputed the calculation of damages under the lease.", {"evidence_id": "a"}),
                   Chunk("Contracts that restrain a person from practicing a profession are void by statute.", {"evidence_id": "a"})])
        top = store.query("non-compete agreements restraint of trade", k=1)
        self.assertIn("restrain", top[0].text)
        store.close()


if __name__ == "__main__":
    unittest.main()
