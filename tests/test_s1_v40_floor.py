import unittest
import numpy as np
from tools.s1_v40_floor import measure, fixture, battery, SR


class AcousticControls(unittest.TestCase):
    def test_synthetic_controls_dont_confuse_gain_hiss_cutoff_and_dropout(self):
        x,a,q=fixture(12)
        b=measure(x,a,q)
        z=battery(x,a,q,seed=22)
        self.assertLess(abs(z["attenuated"]["floor_hf_p90_drel"]-b["floor_hf_p90_drel"]),1e-8)
        self.assertGreater(z["hiss_broadband"]["floor_hf_p90_drel"]-b["floor_hf_p90_drel"],15)
        self.assertGreater(z["hiss_broadband"]["floor_p90_drel"]-b["floor_p90_drel"],15)
        self.assertLess(z["bandwidth_cut"]["speech_hf_db"]-b["speech_hf_db"],-15)
        self.assertGreater(z["short_dropout"]["dropout_fraction"]-b["dropout_fraction"],.06)
        self.assertLess(abs(z["short_dropout"]["floor_p90_drel"]-b["floor_p90_drel"]),.1)

    def test_shape_sample_support_and_full_clipping_fail(self):
        x,a,q=fixture(3)
        with self.assertRaises(ValueError):
            measure(x[:-1],a,q)
        with self.assertRaises(ValueError):
            measure(x,a,a)
        with self.assertRaises(ValueError):
            measure(np.ones_like(x),a,q)
        with self.assertRaises(ValueError):
            measure(x,a,q,sr=32000)

    def test_more_noise_gives_larger_floor_signal_under_fixed_mask(self):
        x,a,q=fixture(5)
        aa=battery(x,a,q,seed=8,snr_db=41)["hiss_broadband"]
        bb=battery(x,a,q,seed=8,snr_db=31)["hiss_broadband"]
        self.assertAlmostEqual(bb["floor_p90_drel"]-aa["floor_p90_drel"],10,delta=.6)
        self.assertAlmostEqual(bb["floor_hf_p90_drel"]-aa["floor_hf_p90_drel"],10,delta=.75)
