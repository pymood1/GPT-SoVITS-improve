"""Positive synthetic pitch controls."""
import unittest
import numpy as np

from tools import s1_pitch_resolution_audit as p


class ResolutionTests(unittest.TestCase):
    def test_raised_cosine_plateau_and_support(self):
        values = p.envelope(np.array([1.44, 1.456, 1.47, 1.50, 1.53, 1.544, 1.56]), 60)
        np.testing.assert_allclose(values, [0, 0, 1, 1, 1, 0, 0], atol=1e-12)

    def test_baseline_probe_windows_avoid_longest_dip_even_with_frame_margin(self):
        for name in ("before", "after"):
            lo, hi = p.WINDOWS[name]
            times = np.linspace(lo/100-.025, (hi-1)/100+.025, 100)
            self.assertFalse(np.any(p.envelope(times, max(p.DURATIONS_MS))))

    def test_positive_and_neutral_with_same_length(self):
        x = p.make_pcm(1.5, 120, 0.)
        y = p.make_pcm(0., 120, 0.)
        self.assertEqual(x.shape, y.shape)
        self.assertTrue(np.any(x != y))
        self.assertEqual(x.dtype, np.int16)
        self.assertFalse(np.any(x == -32768))

    def test_known_bend_and_neutral_control(self):
        result = p.measure(depths=(1.5,), durations=(120,), phases=(0.,))
        self.assertEqual(result["control"], dict(attempted=1, supported=1, false_deltas=0))
        row = result["conditions"][0]
        self.assertEqual((row["attempted"],row["supported"],row["detected"]),(1,1,1))
        self.assertAlmostEqual(row["measured_median_st"], -1.5, delta=.3)


if __name__ == "__main__":
    unittest.main()
