"""Synthetic CPU controls; not evidence of performance on natural speech."""
import unittest

import numpy as np

from tools.s1_pitch_guard import FRAME, SR, FramePitch, analyze_frame, window_median


def tone(hz, phase=0.):
    return np.sin(2 * np.pi * hz * np.arange(FRAME) / SR + phase)


class PitchGuardTests(unittest.TestCase):
    def test_weak_fundamental_not_accepted_as_high_pitch(self):
        for phase in (0., .8, 1.6, 2.4):
            for strength in (.1, .2):
                with self.subTest(phase=phase, strength=strength):
                    result = analyze_frame(strength * tone(120, phase) + tone(240, .3))
                    self.assertEqual(result.status, "octave_ambiguous")
                    self.assertAlmostEqual(result.hz, 240, delta=4)
                    self.assertAlmostEqual(result.alternative_hz, 120, delta=2)

    def test_pure_true_high_tone_not_halved(self):
        for phase in (0., .8, 1.6, 2.4):
            result = analyze_frame(tone(240, phase))
            self.assertEqual(result.status, "voiced")
            self.assertAlmostEqual(result.hz, 240, delta=4)

    def test_real_local_pitch_drop_survives(self):
        before = [analyze_frame(tone(120, p)) for p in np.arange(5) / 3]
        dip = [analyze_frame(tone(109, p)) for p in np.arange(5) / 3]
        self.assertAlmostEqual(window_median(before), 120, delta=2)
        self.assertAlmostEqual(window_median(dip), 109, delta=2)

    def test_amplitude_change_not_misread_as_pitch(self):
        for gain in (.001, .05, .5, 1.):
            result = analyze_frame(gain * tone(120))
            self.assertEqual(result.status, "voiced")
            self.assertAlmostEqual(result.hz, 120, delta=2)

    def test_silence_and_seeded_noise_are_unvoiced(self):
        self.assertEqual(analyze_frame(np.zeros(FRAME)).status, "unvoiced")
        rng = np.random.default_rng(247)
        for _ in range(20):
            self.assertEqual(analyze_frame(rng.normal(size=FRAME)).status, "unvoiced")

    def test_invalid_input(self):
        self.assertEqual(analyze_frame(np.zeros(FRAME - 1)).status, "invalid")
        self.assertEqual(analyze_frame(np.full(FRAME, np.nan)).status, "invalid")

    def test_abstain_on_ambiguous_or_insufficient_window(self):
        good = [FramePitch("voiced", 120.)] * 5
        self.assertIsNone(window_median(good + [FramePitch("octave_ambiguous", 240., 120.)]))
        self.assertIsNone(window_median(good[:-1]))
        self.assertIsNone(window_median(good + [FramePitch("unvoiced")] * 2))
        self.assertEqual(window_median(good + [FramePitch("unvoiced")]), 120.)


if __name__ == "__main__":
    unittest.main()
