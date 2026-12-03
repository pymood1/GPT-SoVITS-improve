import unittest
from tools.s1_v33_worker import validate_inventory, eligible_prompts


class PinnedInventory(unittest.TestCase):
    def test_rejects_snapshot_count_drift(self):
        good = {"metadata_floor_met": True,
                "calibration": {"rows": 260, "speakers": 40, "bins": {"3-8": 70, "9-12": 65}},
                "audit": {"rows": 97, "speakers": 17, "bins": {"3-8": 25, "9-12": 22}}}
        validate_inventory(good)
        good["audit"]["rows"] = 96
        with self.assertRaisesRegex(ValueError, "drift"):
            validate_inventory(good)

    def test_prompt_duration_does_not_use_audit(self):
        rows = [dict(id=str(i), seconds=v) for i,v in enumerate((.8, 2.99, 3.21, 4.5))]
        self.assertEqual(eligible_prompts(rows), {"2", "3"})
        with self.assertRaisesRegex(ValueError, "prompt"):
            eligible_prompts(rows[:2])

    def test_mp3_decoder_preserves_source_rate(self):
        import io
        import shutil
        import subprocess
        import tempfile
        from pathlib import Path
        import numpy as np
        from scipy.io import wavfile
        from tools.s1_v33_worker import decode_source

        if not shutil.which("ffmpeg"):
            self.skipTest("ffmpeg not available")
        encoded = io.BytesIO()
        wavfile.write(encoded, 44100, (np.sin(np.arange(22050) / 10) * 3000).astype(np.int16))
        mp3 = subprocess.check_output(["ffmpeg","-v","error","-f","wav","-i","pipe:0",
                                       "-f","mp3","pipe:1"], input=encoded.getvalue())
        with tempfile.TemporaryDirectory() as tmp:
            audio, sr = decode_source(mp3, Path(tmp) / "sample.wav")
        self.assertEqual(sr, 44100)
        self.assertGreater(len(audio), 20000)
