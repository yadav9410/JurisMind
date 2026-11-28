"""Rate limiter tests using a fake clock (no real sleeping)."""
import tempfile
import unittest
from pathlib import Path

from jurismind.ratelimit import RateLimiter, RateLimitExceeded


class FakeTime:
    def __init__(self):
        self.now = 1000.0
        self.slept = []

    def clock(self):
        return self.now

    def sleep(self, seconds):
        self.slept.append(seconds)
        self.now += seconds


class RateLimiterTests(unittest.TestCase):
    def make(self, windows, **kw):
        t = FakeTime()
        return RateLimiter(windows, clock=t.clock, sleep=t.sleep, **kw), t

    def test_allows_calls_under_limit_without_sleeping(self):
        rl, t = self.make([(60, 5)])
        for _ in range(5):
            rl.acquire()
        self.assertEqual(t.slept, [])

    def test_sixth_call_waits_for_oldest_to_expire(self):
        rl, t = self.make([(60, 5)])
        for _ in range(5):
            rl.acquire()
        rl.acquire()
        self.assertEqual(len(t.slept), 1)
        self.assertAlmostEqual(t.slept[0], 60, delta=1)

    def test_long_wait_raises_instead_of_sleeping(self):
        rl, t = self.make([(3600, 2)], max_wait=75)
        rl.acquire(); rl.acquire()
        with self.assertRaises(RateLimitExceeded) as ctx:
            rl.acquire()
        self.assertGreater(ctx.exception.wait_seconds, 3000)
        self.assertEqual(t.slept, [])

    def test_token_amounts_and_settle(self):
        rl, t = self.make([(60, 8000)], max_wait=120)
        ev = rl.acquire(7000)          # estimate
        rl.settle(ev, 2000)            # real usage was much lower
        rl.acquire(5000)               # now fits without waiting (2000 + 5000 <= 8000)
        self.assertEqual(t.slept, [])

    def test_oversized_single_call_is_let_through_when_window_empty(self):
        rl, t = self.make([(60, 100)])
        rl.acquire(500)
        self.assertEqual(t.slept, [])

    def test_empty_windows_means_unlimited(self):
        rl, t = self.make([])
        for _ in range(1000):
            rl.acquire()
        self.assertEqual(t.slept, [])

    def test_usage_is_persisted_between_instances(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "usage.json"
            t = FakeTime()
            a = RateLimiter([(3600, 50)], clock=t.clock, sleep=t.sleep, state_file=f)
            a.acquire(); a.acquire(); a.acquire()
            b = RateLimiter([(3600, 50)], clock=t.clock, sleep=t.sleep, state_file=f)
            self.assertEqual(b.usage()[0]["used"], 3)

    def test_corrupt_state_file_is_ignored(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "usage.json"
            f.write_text("not json")
            rl = RateLimiter([(60, 5)], state_file=f)
            self.assertEqual(rl.usage()[0]["used"], 0)


if __name__ == "__main__":
    unittest.main()
