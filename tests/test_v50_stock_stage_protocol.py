import math
import unittest
from copy import deepcopy

from tools.kaggle_s1_stock_v5dev_exact_v50 import STAGE_PROFILE, SOURCE_KERNEL, validate_request, validate_stage_receipt
from tools.v50_stock_render_probe import fail_enum
from tools.v50_stock_stage_protocol import EXPECTED, LABELS, profile_cases


def fake_trace():
    return {"wall_ms": 1000, "cuda_interval_ms": 990,
            "stages": {k: {"calls": n, "host_interval_ms": 14, "cuda_interval_ms": 32}
                       for k, n in EXPECTED.items()}}


class ProfileTests(unittest.TestCase):
    def exercise(self, *, perturb=False, unstable=False, overhead=0.04):
        now = 0.0
        calls = []

        def render(label, seed, profiling):
            nonlocal now
            now += 1.0 + (overhead if profiling else 0)
            calls.append((label, seed, profiling))
            pcm = b"xx" if profiling and perturb else b"aa"
            if unstable and not profiling and calls.count((label, seed, profiling)) > 1:
                pcm = b"yy"
            return pcm, fake_trace() if profiling else None

        answer = profile_cases(render, sync=lambda: None, clock=lambda: now)
        for label in LABELS:
            self.assertEqual([on for name, _, on in calls if name == label],
                             [False, False, True, False, True, False, False])
        return answer

    def test_pinned_profile_request_and_valid_summary(self):
        validate_request(dict(code_sha="a"*40, profile=STAGE_PROFILE, source_kernel=SOURCE_KERNEL))
        r = self.exercise()
        self.assertEqual(set(r), set(LABELS))
        for case in r.values():
            self.assertTrue(case["stage_timing_usable"])
            self.assertAlmostEqual(case["profile_delta_ms"], 40)
        safe = dict(status="completed", stage="finished", last_passed_stage="stage_profile",
                    stock_only=True, profile_only=True, stage_profiles=r)
        self.assertEqual(validate_stage_receipt(safe), safe)
        for key, val in (("prompt", "private"), ("max_abs_delta_ms", math.nan),
                         ("profile_pcm_exact", 1), ("stage_timing_usable", False)):
            bad = deepcopy(safe)
            bad["stage_profiles"]["short"][key] = val
            with self.assertRaises(ValueError):
                validate_stage_receipt(bad)
        bad = deepcopy(safe)
        bad["stage_profiles"]["medium"]["profile"]["stages"]["text_frontend"]["calls"] = 2
        with self.assertRaises(ValueError):
            validate_stage_receipt(bad)

    def test_rejects_audio_change_and_stock_instability(self):
        with self.assertRaisesRegex(ValueError, "Profiler changed"):
            self.exercise(perturb=True)
        with self.assertRaisesRegex(ValueError, "Stock repeat changed"):
            self.exercise(unstable=True)

    def test_safe_failed_profile_classifiers(self):
        for detail, expected in (("Stock repeat changed native PCM", "stock_repeat_unstable"),
                                 ("Profiler changed native PCM", "profile_pcm_mismatch"),
                                 ("Unexpected stage call count: private string", "stage_count_mismatch")):
            kind = fail_enum(ValueError(detail))
            self.assertEqual(kind, expected)
            row = dict(stock_only=True, profile_only=True, status="failed", stage="stage_profile",
                       last_passed_stage="reference_audio", failure_kind=kind)
            self.assertEqual(validate_stage_receipt(row), row)
            with self.assertRaises(ValueError):
                validate_stage_receipt(dict(row, error=detail))

    def test_intrusive_profile_drops_timings(self):
        for case in self.exercise(overhead=0.4).values():
            self.assertFalse(case["stage_timing_usable"])
            self.assertNotIn("profile", case)


if __name__ == "__main__":
    unittest.main()
