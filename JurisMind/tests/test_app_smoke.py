"""Smoke test for app.py using a stand-in for Streamlit.

It cannot check how the page LOOKS, but it runs the real app code through the main flows
(first load, blocked run, successful run, rendering every tab, saved-example view) so typos,
wrong names and bad function calls show up in seconds instead of in your browser.
"""
import json
import runpy
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

try:
    from helpers import GOOD_DRAFT, FakeCL, FakeLLM, PlainGraph, make_deps
except ImportError:
    from tests.helpers import GOOD_DRAFT, FakeCL, FakeLLM, PlainGraph, make_deps

from jurismind import config
from jurismind.pipeline import JurisMindPipeline, StoreFactory
from jurismind.store import PassageStore
from jurismind.tracing import Tracer

ROOT = Path(__file__).resolve().parent.parent


class SessionState(dict):
    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError:
            raise AttributeError(key)

    def __setattr__(self, key, value):
        self[key] = value


def fake_streamlit(clicks=()):
    st = MagicMock(name="streamlit")
    st.session_state = SessionState()
    st.cache_resource = lambda fn: fn

    def make_cols(spec):
        count = spec if isinstance(spec, int) else len(spec)
        cols = []
        for _ in range(count):
            col = MagicMock()
            col.button.side_effect = lambda label, **kw: label in clicks
            cols.append(col)
        return cols

    st.columns.side_effect = make_cols
    st.tabs.side_effect = lambda labels: [MagicMock() for _ in labels]
    st.selectbox.side_effect = lambda label, options, index=0, **kw: options[index]
    st.slider.side_effect = lambda label, lo, hi, value, **kw: value
    st.toggle.return_value = True
    st.text_input.return_value = ""
    st.button.side_effect = lambda label, **kw: label in clicks
    return st


def run_app(clicks=(), session=None, keys=True):
    st = fake_streamlit(clicks)
    if session:
        st.session_state.update(session)
    with patch.dict(sys.modules, {"streamlit": st}), \
            patch.object(config, "GROQ_API_KEY", "g" if keys else ""), \
            patch.object(config, "COURTLISTENER_TOKEN", "c" if keys else ""), \
            tempfile.TemporaryDirectory() as tmp, \
            patch.object(config, "CACHE_ROOT", Path(tmp)):
        runpy.run_path(str(ROOT / "app.py"))
    return st


def real_result():
    llm = FakeLLM([GOOD_DRAFT])
    deps = make_deps(llm, FakeCL())
    factory = StoreFactory(lambda: PassageStore(use_chroma=False))
    deps.store_factory = factory
    pipe = JurisMindPipeline(deps, factory, tracer=Tracer(error="off"), graph_factory=PlainGraph)
    return pipe.run(matter="m", jurisdictions=["California", "New York", "Texas"], issues="i")


class AppSmokeTests(unittest.TestCase):
    def test_first_load_prefills_example_and_shows_no_result(self):
        st = run_app()
        self.assertIn("Matter", st.text_area.call_args_list[0].args[0])
        self.assertIsNone(st.session_state["result"])
        self.assertEqual(st.session_state["runs"], 0)

    def test_run_without_keys_is_blocked_with_clear_errors(self):
        st = run_app(clicks=("Run JurisMind",), keys=False)
        messages = " ".join(str(c.args[0]) for c in st.error.call_args_list)
        self.assertIn("Groq", messages)
        self.assertIn("CourtListener", messages)
        self.assertIsNone(st.session_state["result"])

    def test_api_key_inputs_and_sidebar_status_are_removed(self):
        st = run_app()
        st.text_input.assert_not_called()
        st.subheader.assert_not_called()

    def test_successful_run_stores_result_and_counts_the_run(self):
        result = real_result()

        class FakePipeline:
            def __init__(self, *a, **k): pass
            def run(self, **kw):
                kw["on_log"]("Planner: test line")
                return result

        with patch("jurismind.pipeline.build_dependencies", return_value=(MagicMock(), MagicMock())), \
                patch("jurismind.pipeline.JurisMindPipeline", FakePipeline):
            st = run_app(clicks=("Run JurisMind",))
        self.assertEqual(st.session_state["result"]["status"], "verified")
        self.assertEqual(st.session_state["runs"], 1)
        self.assertEqual(st.session_state["result_source"], "live")
        st.success.assert_called()                      # the result banner was rendered
        st.download_button.assert_not_called()          # (buttons live inside tab/column mocks)

    def test_run_limit_blocks_the_fourth_demo_run(self):
        st = run_app(clicks=("Run JurisMind",), session={"runs": config.MAX_RUNS_PER_SESSION})
        self.assertTrue(any("limited" in str(c.args[0]) for c in st.error.call_args_list))

    def test_pipeline_crash_is_reported_not_raised(self):
        class Boom:
            def __init__(self, *a, **k): pass
            def run(self, **kw): raise RuntimeError("kaboom")
        with patch("jurismind.pipeline.build_dependencies", return_value=(MagicMock(), MagicMock())), \
                patch("jurismind.pipeline.JurisMindPipeline", Boom):
            st = run_app(clicks=("Run JurisMind",))
        self.assertTrue(any("kaboom" in str(c.args[0]) for c in st.error.call_args_list))
        self.assertIsNone(st.session_state["result"])

    def test_rendering_every_tab_for_each_status(self):
        base = real_result()
        for status in ("verified", "needs_review", "no_sources"):
            result = dict(base, status=status, warnings=["a warning"], trace_url="https://t/1")
            st = run_app(session={"result": result, "result_source": "live"})
            st.tabs.assert_called_once()

    def test_saved_demo_can_be_viewed(self):
        demo = real_result()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "demo_result.json"
            path.write_text(json.dumps(demo))
            with patch.object(config, "DEMO_FILE", path):
                st = run_app(clicks=("View saved example run",))
        self.assertEqual(st.session_state["result_source"], "saved")
        self.assertEqual(st.session_state["result"]["status"], "verified")


if __name__ == "__main__":
    unittest.main()
