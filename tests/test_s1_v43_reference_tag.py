import unittest

import numpy as np

from tools.s1_v43_reference_tag import REL_DB, TAGS, diagonal_control, tagged_reference


class TagControl(unittest.TestCase):
    def test_isolated_tags_and_gain_control(self):
        for sr in (16000, 32000,48000):
            t = np.arange(2*sr)/sr
            x = .12*np.sin(2*np.pi*180*t) + .002*np.random.default_rng(42).normal(size=len(t))
            w = {f:tagged_reference(x,sr,f) for f in TAGS}
            for y in w.values():
                self.assertAlmostEqual(10*np.log10(np.mean((y-x)**2)/np.mean(x*x)),REL_DB,places=10)
            d=diagonal_control({"clean":x,**w},sr)
            for m in d.values():
                self.assertGreater(m["own_vs_wrong"],20.)
                self.assertLess(abs(m["wrong_vs_clean"]),.01)
            g=diagonal_control({"clean":x,TAGS[0]:.2*x,TAGS[1]:.6*x},sr)
            self.assertLess(max(abs(s) for obj in g.values() for s in obj.values()),1e-8)

    def test_invalid_tag_length_and_headroom_reject(self):
        sr=16000
        x=np.full(sr,.999)
        with self.assertRaisesRegex(ValueError,"headroom"):
            tagged_reference(x,sr,TAGS[0])
        with self.assertRaisesRegex(ValueError,"predeclared"):
            tagged_reference(x,sr,700)
        with self.assertRaisesRegex(ValueError,"matched"):
            diagonal_control({"clean":x,TAGS[0]:x[1:],TAGS[1]:x},sr)
