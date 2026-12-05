"""CPU protocol tests with an instrumented fake renderer (no model/GPU)."""
from collections import Counter
import unittest

from tools.stock_v5dev_exact_protocol import (
    InvalidBenchmark, Render, SEEDS, WARMUP_SEED, benchmark
)


class Fake:
    def __init__(self):
        self.calls = []
        self.count = Counter()
        self.pcm_mismatch = set()
        self.drift = {}
        self.miss = set()
        self.baseline_hit = set()
        self.slow = False

    def __call__(self, seed, on):
        self.calls.append((seed, on))
        self.count[seed, on] += 1
        pcm = seed.to_bytes(2, "little")
        if (on and seed in self.pcm_mismatch
                or self.count[seed, on] == self.drift.get((seed, on))):
            pcm = b"XX"
        hits = int((on and seed not in self.miss) or (not on and seed in self.baseline_hit))
        return Render(pcm, (1.001 if self.slow else .997) if on else 1., hits)


class ProtocolTests(unittest.TestCase):
    def test_parity_and_order(self):
        fake = Fake()
        fake.miss.add(WARMUP_SEED)
        result = benchmark(fake)
        self.assertEqual(result["identical_pcm_pairs"], 6)
        self.assertEqual(result["warmed_requests_with_hits"], 6)
        self.assertAlmostEqual(result["paired_median_savings_ms"], 3.)
        self.assertEqual(result["pairs_faster"], 6)
        for i, seed in enumerate(SEEDS):
            self.assertEqual([on for s, on in fake.calls if s == seed],
                             [bool(i % 2), not bool(i % 2)])

    def test_regression_is_reported_as_slower(self):
        fake = Fake()
        fake.slow = True
        result = benchmark(fake)
        self.assertLess(result["paired_median_savings_ms"], 0.)
        self.assertEqual(result["pairs_faster"], 0)

    def test_one_missed_request_cannot_be_hidden_by_other_hits(self):
        fake = Fake()
        fake.miss.add(SEEDS[-1])
        with self.assertRaisesRegex(InvalidBenchmark, "did not hit"):
            benchmark(fake)

    def test_baseline_hit_is_rejected(self):
        fake = Fake()
        fake.baseline_hit.add(SEEDS[0])
        with self.assertRaisesRegex(InvalidBenchmark, "Baseline took"):
            benchmark(fake)

    def test_early_and_late_stock_drift(self):
        for count, message in ((3, "before timing"), (4, "end of timing")):
            fake = Fake()
            fake.drift[WARMUP_SEED, False] = count
            with self.assertRaisesRegex(InvalidBenchmark, message):
                benchmark(fake)

    def test_discriminate_pcm_regression_from_stock_instability(self):
        for unstable, message in ((False, "PCM changed"), (True, "failed seed")):
            fake = Fake()
            fake.pcm_mismatch.add(SEEDS[0])
            if unstable:
                fake.drift[SEEDS[0], False] = 2
            with self.assertRaisesRegex(InvalidBenchmark, message):
                benchmark(fake)

    def test_reject_invalid_clock_observation(self):
        with self.assertRaisesRegex(InvalidBenchmark, "Invalid native PCM"):
            benchmark(lambda *args: Render(b"XX", float("nan"), 0))


if __name__ == "__main__":
    unittest.main()
