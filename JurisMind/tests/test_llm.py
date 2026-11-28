"""LLM wrapper tests with a scripted fake chat model (no network, no sleeping)."""
import unittest

from jurismind.llm import (LLMClient, LLMError, PromptTooLarge, parse_json_object,
                           parse_retry_seconds)


class FakeResponse:
    def __init__(self, content, total_tokens=100, finish_reason="stop"):
        self.content = content
        self.usage_metadata = {"total_tokens": total_tokens}
        self.response_metadata = {"finish_reason": finish_reason}


class FakeChat:
    """Pops scripted results: either a FakeResponse or an Exception to raise."""
    def __init__(self, script):
        self.script, self.calls = list(script), []

    def invoke(self, messages, config=None):
        self.calls.append((messages, config))
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def make_client(script, **kw):
    chat = FakeChat(script)
    slept = []
    client = LLMClient(api_key="k", chat_factory=lambda *a, **k: chat, sleep=slept.append, **kw)
    return client, chat, slept


class ParsingTests(unittest.TestCase):
    def test_parse_retry_seconds_formats(self):
        self.assertAlmostEqual(parse_retry_seconds("Please try again in 7.5s. Need more"), 7.5)
        self.assertAlmostEqual(parse_retry_seconds("try again in 6m50.832s"), 410.832, places=2)
        self.assertAlmostEqual(parse_retry_seconds("try again in 120ms"), 0.12)
        self.assertIsNone(parse_retry_seconds("something else"))

    def test_parse_json_variants(self):
        self.assertEqual(parse_json_object('{"a": 1}'), {"a": 1})
        self.assertEqual(parse_json_object('```json\n{"a": 1}\n```'), {"a": 1})
        self.assertEqual(parse_json_object('Sure! Here it is: {"a": [1, 2]} hope that helps'), {"a": [1, 2]})
        self.assertIsNone(parse_json_object("no json here"))
        self.assertIsNone(parse_json_object(""))


class AskTests(unittest.TestCase):
    def test_basic_answer_counts_tokens_and_names_the_run(self):
        client, chat, _ = make_client([FakeResponse("  hello  ", total_tokens=321)])
        out = client.ask("sys", "user", label="planner", config={"callbacks": ["cb"]})
        self.assertEqual(out, "hello")
        self.assertEqual(client.tokens_used, 321)
        self.assertEqual(chat.calls[0][1]["run_name"], "planner")
        self.assertEqual(chat.calls[0][1]["callbacks"], ["cb"])

    def test_fast_flag_uses_fast_model_bucket(self):
        client, _, _ = make_client([FakeResponse("x", 10), FakeResponse("y", 20)],
                                   model="big", fast_model="small")
        client.ask("s", "u", fast=True)
        client.ask("s", "u")
        self.assertEqual(client.tokens_by_model, {"small": 10, "big": 20})

    def test_rate_limit_error_sleeps_then_retries(self):
        err = Exception("Error code: 429 - Rate limit reached. Please try again in 3.5s.")
        client, _, slept = make_client([err, FakeResponse("ok")])
        self.assertEqual(client.ask("s", "u"), "ok")
        self.assertTrue(any(abs(s - 4.0) < 0.01 for s in slept))

    def test_daily_limit_raises_instead_of_waiting(self):
        err = Exception("429 rate limit on tokens per day (TPD). Please try again in 6m50.8s")
        client, _, slept = make_client([err])
        with self.assertRaises(LLMError):
            client.ask("s", "u")
        self.assertEqual(slept, [])

    def test_request_too_large_is_not_retried(self):
        client, chat, _ = make_client([Exception("413 Request too large for model on tokens per minute")])
        with self.assertRaises(PromptTooLarge):
            client.ask("s", "u")
        self.assertEqual(len(chat.calls), 1)

    def test_prompt_with_no_room_for_answer_is_refused_before_calling(self):
        client, chat, _ = make_client([], tpm=2000)
        with self.assertRaises(PromptTooLarge):
            client.ask("s", "x" * 6000)
        self.assertEqual(chat.calls, [])

    def test_max_tokens_is_shrunk_to_fit(self):
        client, chat, _ = make_client([FakeResponse("ok")], tpm=3000)
        client.ask("s", "x" * 3000, max_tokens=2500)  # ~1000 tokens in -> at most ~2000 out
        self.assertEqual(len(chat.calls), 1)

    def test_empty_answer_due_to_length_retries_with_bigger_budget(self):
        client, chat, _ = make_client([FakeResponse("", finish_reason="length"), FakeResponse("done")])
        self.assertEqual(client.ask("s", "u", max_tokens=600), "done")
        self.assertEqual(len(chat.calls), 2)

    def test_empty_answer_otherwise_raises(self):
        client, _, _ = make_client([FakeResponse("", finish_reason="stop")])
        with self.assertRaises(LLMError):
            client.ask("s", "u")

    def test_network_error_retries_then_gives_up(self):
        client, chat, slept = make_client([Exception("connection reset")] * 4)
        with self.assertRaises(LLMError):
            client.ask("s", "u")
        self.assertEqual(len(chat.calls), 4)

    def test_ask_json_repairs_once(self):
        client, chat, _ = make_client([FakeResponse("not json at all"), FakeResponse('{"ok": true}')])
        self.assertEqual(client.ask_json("s", "u"), {"ok": True})
        self.assertEqual(len(chat.calls), 2)

    def test_ask_json_returns_none_after_failed_repair(self):
        client, _, _ = make_client([FakeResponse("nope"), FakeResponse("still nope")])
        self.assertIsNone(client.ask_json("s", "u"))

    def test_missing_key_raises(self):
        with self.assertRaises(LLMError):
            LLMClient(api_key="")


if __name__ == "__main__":
    unittest.main()
