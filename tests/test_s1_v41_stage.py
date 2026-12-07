import unittest

import numpy as np

from tools.s1_v40_floor import SR
from tools.s1_v41_stage import inspect_fragment


class StageProbe(unittest.TestCase):
    def setUp(self):
        t = np.arange(2*SR)/SR
        self.raw = np.where(t < 1.75, .12*np.sin(2*np.pi*239*t),
                            .0005*np.sin(2*np.pi*9361*t)).astype(np.float32)
        self.a = np.rint(self.raw*32767).astype(np.int16)
        self.pad = 14400
        self.b = np.pad(self.a, (0, self.pad))

    def score(self):
        return inspect_fragment(self.raw, self.a, self.b, pad_samples=self.pad)

    def test_generated_tail_survives_pcm_and_padding_is_zero(self):
        r = self.score()
        self.assertTrue(r["native_prefix_equal"])
        self.assertLessEqual(r["max_pcm_error_lsb"], .502)
        self.assertEqual(r["known_padding"]["exact_zero_samples"], SR//5)
        before = r["generated_edge_before_pcm"]["floor_hf_p90_drel"]
        after = r["generated_edge_after_pcm"]["floor_hf_p90_drel"]
        self.assertLess(abs(before-after), .1)
        self.assertGreater(after-r["known_padding"]["floor_hf_p90_drel"], 100.)

    def test_prefix_mismatch_and_nonzero_pad_fail(self):
        self.b[0] += 1
        with self.assertRaisesRegex(ValueError, "altered"):
            self.score()
        self.b[0] = self.a[0]
        self.b[-1] += 1
        with self.assertRaisesRegex(ValueError, "not exact-zero"):
            self.score()

    def test_beyond_native_quantization_is_not_stage_match(self):
        self.b[0] = self.a[0] = 5
        with self.assertRaisesRegex(ValueError, "rounding"):
            self.score()


if __name__ == "__main__":
    unittest.main()
