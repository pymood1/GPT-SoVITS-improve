"""Replay guards and paired perturbation smoke tests."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.io.wavfile import write

from s1_v40_floor import SR, fixture
from s1_v40_replay import replay


class ReplayTests(unittest.TestCase):
    def test_paired_controls_and_alignment_guards(self):
        x, _, _ = fixture()
        with tempfile.TemporaryDirectory() as d:
            wav = Path(d) / "fixture.wav"
            pcm = np.round(x * 32768).astype(np.int16)
            write(wav, SR, pcm)
            active = [[.35, 1.22], [1.66, 2.58]]
            quiet = [[0, .27], [1.32, 1.58], [2.69, 3]]
            r = replay(wav, active, quiet, [.68, .90])["deltas"]
            self.assertLess(max(abs(v) for v in r["gain"].values()), 1e-10)
            h = [r[f"hiss_{s}"]["floor_hf_p90_drel"] for s in (48, 42, 36)]
            self.assertTrue(0 < h[0] < h[1] < h[2])
            self.assertLess(r["lowpass"]["speech_hf_db"], -10.)
            self.assertGreater(r["drop"]["dropout_fraction"], .07)
            with self.assertRaisesRegex(ValueError, "wholly"):
                replay(wav, active, quiet, [1.1, 1.35])
            write(wav, 24000, pcm)
            with self.assertRaisesRegex(ValueError, "48 kHz"):
                replay(wav, active, quiet, [.68, .90])


if __name__ == "__main__":
    unittest.main()
