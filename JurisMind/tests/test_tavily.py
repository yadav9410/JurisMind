import unittest

from jurismind.tools.tavily import StatuteSearch


class FakeResp:
    def raise_for_status(self): pass
    def json(self):
        return {"results": [{"title": "Cal. Bus. & Prof. Code 16600", "url": "https://leginfo.legislature.ca.gov/x",
                             "content": "Every contract by which anyone is restrained from engaging in a lawful profession is void."}]}


class FakeSession:
    def __init__(self): self.calls = []
    def post(self, url, **kw):
        self.calls.append((url, kw)); return FakeResp()


class TavilyTests(unittest.TestCase):
    def test_disabled_without_key(self):
        s = StatuteSearch(api_key="", session=FakeSession())
        self.assertFalse(s.enabled)
        self.assertEqual(s.search("q", "California"), [])

    def test_search_builds_statute_evidence_and_caches(self):
        sess = FakeSession()
        s = StatuteSearch(api_key="tvly-x", session=sess)
        out = s.search("section 16600", "California")
        self.assertEqual(out[0].source_type, "statute")
        self.assertTrue(out[0].evidence_id.startswith("web-"))
        self.assertIn("leginfo.legislature.ca.gov", sess.calls[0][1]["json"]["include_domains"])
        self.assertEqual(sess.calls[0][1]["headers"]["Authorization"], "Bearer tvly-x")
        s.search("section 16600", "California")
        self.assertEqual(len(sess.calls), 1)  # second call served from memory


if __name__ == "__main__":
    unittest.main()
