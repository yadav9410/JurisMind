"""Offline tests with a fake session (no network, no token needed).
Run: python -m unittest discover -s tests -v
"""
import tempfile
import unittest
from pathlib import Path

from unittest.mock import patch

from jurismind.ratelimit import RateLimiter
from jurismind.tools.courtlistener import CourtListenerClient


class FakeResponse:
    def __init__(self, payload, status=200):
        self._payload, self.status_code, self.headers, self.text = payload, status, {}, ""
        self.ok = status < 400

    def json(self):
        return self._payload


class FakeSession:
    def __init__(self, payload, status=200):
        self.payload, self.status, self.calls = payload, status, []

    def request(self, method, url, **kwargs):
        self.calls.append((method, url, kwargs))
        return FakeResponse(self.payload, self.status)


SEARCH_PAYLOAD = {"results": [{
    "cluster_id": 123, "caseName": "Edwards v. Arthur Andersen LLP",
    "absolute_url": "/opinion/123/edwards/", "citation": ["44 Cal. 4th 937"],
    "dateFiled": "2008-08-07", "court": "California Supreme Court",
    "opinions": [{"id": 777, "snippet": "non-compete <mark>void</mark> under section 16600"}],
}]}

LOOKUP_PAYLOAD = [
    {"citation": "44 Cal. 4th 937", "status": 200,
     "clusters": [{"case_name": "Edwards v. Arthur Andersen LLP", "absolute_url": "/opinion/123/edwards/"}]},
    {"citation": "999 Cal. 4th 1", "status": 404, "clusters": [], "error_message": "Citation not found"},
    {"citation": "1 Fake Rptr. 2", "status": 400, "clusters": []},
    {"citation": "5 U.S. 137", "status": 300, "clusters": [{"case_name": "A"}, {"case_name": "B"}]},
    {"citation": "10 F.3d 1", "status": 429, "clusters": []},
]


class CourtListenerTests(unittest.TestCase):
    def make(self, payload, tmp, status=200):
        session = FakeSession(payload, status)
        client = CourtListenerClient(token="t", cache_dir=Path(tmp), limiter=RateLimiter([]), session=session)
        return client, session

    def test_search_parses_and_strips_html(self):
        with tempfile.TemporaryDirectory() as tmp:
            client, session = self.make(SEARCH_PAYLOAD, tmp)
            ev = client.search_opinions("non-compete", "California")
            self.assertEqual(len(ev), 1)
            self.assertEqual(ev[0].evidence_id, "cl-123")
            self.assertEqual(ev[0].citation, "44 Cal. 4th 937")
            self.assertNotIn("<mark>", ev[0].text)
            self.assertEqual(session.calls[0][2]["params"]["court"], "cal calctapp")
            self.assertEqual(ev[0].opinion_id, 777)
            self.assertEqual(session.calls[0][2]["headers"]["Authorization"], "Token t")

    def test_second_identical_call_hits_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            client, session = self.make(SEARCH_PAYLOAD, tmp)
            client.search_opinions("non-compete", "California")
            client.search_opinions("non-compete", "California")
            self.assertEqual(len(session.calls), 1)
            self.assertEqual(client.network_calls, 1)

    def test_citation_status_mapping(self):
        with tempfile.TemporaryDirectory() as tmp:
            client, _ = self.make(LOOKUP_PAYLOAD, tmp)
            out = {c.raw: c for c in client.lookup_citations("text")}
            self.assertEqual(out["44 Cal. 4th 937"].status, "verified")
            self.assertTrue(out["44 Cal. 4th 937"].matched_url.endswith("/opinion/123/edwards/"))
            self.assertEqual(out["999 Cal. 4th 1"].status, "not_found")
            self.assertEqual(out["1 Fake Rptr. 2"].status, "invalid")
            self.assertEqual(out["5 U.S. 137"].status, "ambiguous")
            self.assertEqual(out["10 F.3d 1"].status, "unchecked")  # never counted as verified

    def test_missing_token_raises(self):
        from jurismind.tools.courtlistener import CourtListenerError
        with patch("jurismind.config.COURTLISTENER_TOKEN", ""):
            with self.assertRaises(CourtListenerError):
                CourtListenerClient(token="", use_cache=False)

    def test_rate_limited_response_raises_budget_error(self):
        from jurismind.tools.courtlistener import CourtListenerBudgetError
        with tempfile.TemporaryDirectory() as tmp:
            client, session = self.make({}, tmp, status=429)
            with self.assertRaises(CourtListenerBudgetError):
                client.search_opinions("q", "California")
            self.assertEqual(len(session.calls), 1)  # a long throttle is NOT retried

    def test_local_hourly_limit_raises_before_any_network_call(self):
        from jurismind.tools.courtlistener import CourtListenerBudgetError
        with tempfile.TemporaryDirectory() as tmp:
            session = FakeSession(SEARCH_PAYLOAD)
            limiter = RateLimiter([(3600, 1)], max_wait=75)
            client = CourtListenerClient(token="t", cache_dir=Path(tmp), limiter=limiter, session=session)
            client.search_opinions("first query", "California")
            with self.assertRaises(CourtListenerBudgetError):
                client.search_opinions("second query", "California")
            self.assertEqual(len(session.calls), 1)

    def test_get_opinion_text_prefers_plain_text_and_trims(self):
        with tempfile.TemporaryDirectory() as tmp:
            client, _ = self.make({"plain_text": "A" * 100, "html": "<p>ignored</p>"}, tmp)
            self.assertEqual(client.get_opinion_text(5, max_chars=10), "A" * 10)

    def test_get_opinion_text_falls_back_to_html(self):
        with tempfile.TemporaryDirectory() as tmp:
            client, _ = self.make({"plain_text": "", "html_with_citations": "<p>Hello <b>world</b></p>"}, tmp)
            self.assertEqual(client.get_opinion_text(6), "Hello world")

    def test_search_retries_without_highlight_if_api_rejects_it(self):
        class Picky(FakeSession):
            def request(self, method, url, **kwargs):
                self.calls.append((method, url, kwargs))
                if "highlight" in (kwargs.get("params") or {}):
                    r = FakeResponse({}, 400)
                    r.text = "bad parameter"
                    return r
                return FakeResponse(SEARCH_PAYLOAD)
        with tempfile.TemporaryDirectory() as tmp:
            session = Picky(SEARCH_PAYLOAD)
            client = CourtListenerClient(token="t", cache_dir=Path(tmp), limiter=RateLimiter([]), session=session)
            with patch("jurismind.config.CL_HIGHLIGHT", "on"):
                evidence = client.search_opinions("q", "California")
            self.assertEqual(len(evidence), 1)
            self.assertEqual(len(session.calls), 2)
            self.assertNotIn("highlight", session.calls[1][2]["params"])


if __name__ == "__main__":
    unittest.main()
