"""Neutral-control fixture checks. No natural-speech claims."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from scipy.io import wavfile

from tools import s1_pitch_neutral_audit as a


class NeutralAuditTests(unittest.TestCase):
    def test_all_windows_predeclared_and_disjoint(self):
        windows = list(a._windows(48000*3))
        self.assertEqual(len(windows), 3)
        for w in windows:
            before, dip, after = w["before"], w["dip"], w["after"]
            self.assertLess(before[1], dip[0])
            self.assertLess(dip[1], after[0])
            self.assertTrue(all(stop-start == 8 for start, stop in w.values()))

    def test_neutral_delay_is_exact_zero_padding(self):
        x = np.arange(10000, dtype=np.int16)
        y = a._perturb(x, "delay")
        self.assertFalse(np.any(y[:a.DELAY_SAMPLES]))
        np.testing.assert_array_equal(y[a.DELAY_SAMPLES:], x)

    def test_end_to_end_no_collapsed_denominator(self):
        from test_s1_pitch_wav import sample
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"clip.wav"
            wavfile.write(path, 48000, sample())
            result = a.audit([path])
        self.assertEqual(result["clips"], 1)
        self.assertFalse(result["human_listening_performed"])
        for name, report in result["arms"].items():
            with self.subTest(name=name):
                self.assertEqual(report["attempted"], 3)
                self.assertEqual(report["supported"], 3)
                self.assertEqual(report["false_delta_windows"], 0)

    def test_source_selection_skips_weak_original_window_without_relaxing_cutoff(self):
        states = ["unvoiced"] * 160
        states[102:128] = ["voiced"] * 26
        picked = list(a._select_voiced([90, 140], states))
        self.assertEqual(picked[0], a._trio(114))
        self.assertIsNone(picked[1])

    def test_source_selection_does_not_accept_octave_ambiguity(self):
        states = ["unvoiced"] * 170
        states[102:128] = ["voiced"] * 26
        states[114] = "octave_ambiguous"
        self.assertIsNone(list(a._select_voiced([90], states))[0])

    def test_preselection_rejects_remain_in_denominator(self):
        from test_s1_pitch_wav import sample
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"clip.wav"
            wavfile.write(path, 48000, sample())
            with patch.object(a, "_source_voiced_windows", return_value=iter([None]*3)):
                result = a.audit([path], policy="source-voiced")
        self.assertEqual(result["preselection_rejects"], 3)
        self.assertEqual(result["windows_per_clip"], 3)
        self.assertTrue(all(arm["attempted"] == 0 for arm in result["arms"].values()))

    def test_reject_duplicate_clip(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"clip.wav"
            path.touch()
            with self.assertRaisesRegex(ValueError, "duplicate"):
                a.audit([path,path])


if __name__ == "__main__":
    unittest.main()
