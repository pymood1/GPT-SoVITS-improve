import io
import unittest

import numpy as np
import soundfile as sf

from tools.s1_zeroth_heldout_preflight import canonical_pcm, select


class DecodedPanelTests(unittest.TestCase):
    def test_same_signal_different_containers(self):
        values = np.array([200, 500, -900, 1500] * 100, dtype=np.int16)
        data, hashes = [], []
        for container in ("WAV", "FLAC"):
            stream = io.BytesIO()
            sf.write(stream, values, 16000, format=container, subtype="PCM_16")
            data.append(stream.getvalue())
            wave, rate = sf.read(io.BytesIO(data[-1]), dtype="float32")
            sha, reason = canonical_pcm(np, wave, rate)
            self.assertIsNone(reason)
            hashes.append(sha)
        self.assertNotEqual(data[0], data[1])
        self.assertEqual(hashes[0], hashes[1])

    def test_invalid_and_prior_pcm_exclusion(self):
        self.assertEqual(canonical_pcm(np, np.zeros(100), 16000)[1], "near_silent")
        self.assertEqual(canonical_pcm(np, np.ones(100), 16000)[1], "clipping")
        self.assertEqual(canonical_pcm(np, np.ones(100), 8000)[1], "invalid_decoded_pcm")
        rows = {"speaker-a": [("1", "ref", "A", {"reference"}),
                              ("2", "short", "B", {"short_target"}),
                              ("3", "long", "C", {"long_target"})]}
        self.assertEqual(select(rows)[0], 1)
        self.assertEqual(select(rows, blocked_pcm={"B"})[0], 0)
