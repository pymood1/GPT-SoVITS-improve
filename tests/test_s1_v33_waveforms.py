import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from tools.s1_v33_panel import freeze_panel
from tools.s1_v33_waveforms import materialize, scoring_rows


def tone(sr, amp=.1):
    return (amp * np.sin(2 * np.pi * 440 * np.arange(sr // 2) / sr)).astype(np.float32)


class WaveformContract(unittest.TestCase):
    def setUp(self):
        self.panel = freeze_panel(
            [dict(id="ref", speaker_id="r", text="참고 문장", phone_count=30)],
            [dict(id="target", speaker_id="t", text="목표 문장", phone_count=30)])
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dest = Path(self.tmp.name) / "private"
        self.calls = []

    def raw(self, target):
        self.assertEqual(target["id"], "target")
        return tone(44100, .05), 44100

    def render(self, case):
        self.calls.append((case["prompt"]["id"], case["s1_seed"], case["render_seed"]))
        return dict(oracle=(tone(48000, .4), 48000), native=(tone(48000), 48000))

    def test_matched_wavs_and_original_rates(self):
        request, metrics = materialize(self.panel, self.raw, self.render, self.dest)
        self.assertEqual(len(self.calls), 1)
        self.assertEqual([z["label"] for z in request["samples"]], ["raw", "oracle", "native"])
        self.assertEqual([m["input_sr"] for m in metrics], [44100, 48000, 48000])
        for sample in request["samples"]:
            sr, audio = wavfile.read(sample["path"])
            self.assertEqual((sr, len(audio), audio.ndim), (16000, 8000, 1))
            self.assertAlmostEqual(float(np.sqrt(np.mean(audio ** 2))), 10 ** (-23 / 20), places=5)
        self.assertEqual(request["references"][0], request["samples"][0]["path"])

    def test_bad_wave_refused_without_scorer_request(self):
        with self.assertRaisesRegex(ValueError, "waveform"):
            materialize(self.panel, lambda _: (tone(16000, 0), 16000), self.render, self.dest)

    def test_score_identity_and_no_transcript_leak(self):
        request, _ = materialize(self.panel, self.raw, self.render, self.dest)
        src = [dict(z, char_errors=1, char_count=4, _normalized="secret")
               for z in reversed(request["samples"])]
        rows = scoring_rows(self.panel, src)
        self.assertEqual({x["arm"] for x in rows}, {"raw", "oracle", "native"})
        self.assertTrue(all(set(x) == {"case_id", "arm", "char_count", "char_errors"} for x in rows))
        with self.assertRaisesRegex(ValueError, "identity"):
            scoring_rows(self.panel, [dict(src[0], reference_index=2)] + src[1:])
