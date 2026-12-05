"""Controls for exact-origin V40 pair alignment, separate from noise sensitivity."""
import unittest

import numpy as np
from scipy.signal import butter, sosfiltfilt

from s1_v40_floor import SR, fixture
from s1_v40_pair import matched_pair


class PairTests(unittest.TestCase):
    def setUp(self):
        x, a, q = fixture()
        self.x = np.pad(x, (SR//10, SR//10))
        self.a, self.q = (np.pad(z, (SR//10, SR//10)) for z in (a, q))

    def run_pair(self, changed, **kwargs):
        return matched_pair(self.x, changed, self.a, self.q, **kwargs)

    def test_no_op_gain_and_known_offset(self):
        for lag in (-587, 0, 587):
            x = self.x
            y = np.pad(x, (lag, 0)) if lag >= 0 else x[-lag:]
            r = self.run_pair(.36*y, offset_samples=lag)
            self.assertGreater(r["worst_alignment"], .999)
            self.assertLess(max(abs(v) for v in r["paired_delta"].values()), 1e-9)
        with self.assertRaisesRegex(ValueError, "labeled"):
            self.run_pair(self.x[:-SR//4])

    def test_unknown_shift_and_local_edit_are_rejected(self):
        x = self.x
        y = np.r_[np.zeros(745), x[:-745]]
        with self.assertRaisesRegex(ValueError, "Alignment failed"):
            self.run_pair(y)
        y = x.copy()
        p = int(1.9*SR)
        y[p:] = x[p-745:-745]
        with self.assertRaisesRegex(ValueError, "Alignment failed"):
            self.run_pair(y)

    def test_hiss_and_lowpass_arent_misalignment(self):
        x = self.x
        filt = butter(9, 6200, fs=SR, output="sos")
        y = sosfiltfilt(filt, x)
        self.assertLess(self.run_pair(y)["paired_delta"]["speech_hf_db"], -25.)
        noise = np.random.default_rng(90).normal(0, .0003, len(x))
        self.assertGreater(self.run_pair(x + noise)["paired_delta"]["floor_hf_p90_drel"], 5.)


if __name__ == "__main__":
    unittest.main()
