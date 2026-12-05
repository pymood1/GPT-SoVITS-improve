import unittest
from tools.s1_v33_panel import freeze_panel
from tools.s1_v33_scores import PINS, combine


class ScoreJoin(unittest.TestCase):
    def setUp(self):
        self.panel = freeze_panel(
            [dict(id="ref", speaker_id="r", text="참고 문장", phone_count=30)],
            [dict(id="target", speaker_id="t", text="목표 문장", phone_count=30)])
        rows = [dict(text_index=1, reference_index=1, label=arm, char_count=4, char_errors=i)
                for i, arm in enumerate(("raw", "oracle", "native"))]
        self.whisper = dict(backend="ct2_cuda_float32", revision=PINS["whisper"], scores=rows)
        self.xlsr = dict(backend="xlsr_cuda_fp32", revision=PINS["xlsr"],
                         scores=[dict(r, char_count=5) for r in rows[::-1]])
        self.sv = dict(backend="cuda_fp32", scores=[dict(r, speaker_cosine=.9 - i * .1)
                                                  for i, r in enumerate(rows)])

    def test_join_and_separate_denominator_mismatch(self):
        result = combine(self.panel, self.whisper, self.xlsr, self.sv)
        self.assertEqual(result["cross_asr_denominator_mismatches"], 1)
        self.assertEqual(result["recognizers"]["whisper"]["coverage"]["raw"], 1)
        self.assertAlmostEqual(result["speaker"]["native_to_target_mean"], .7)
        self.assertNotIn("raw_to_target_mean", result["speaker"])

    def test_bad_revision_or_incomplete_sv_refused(self):
        with self.assertRaisesRegex(ValueError, "pin"):
            combine(self.panel, dict(self.whisper, revision=None), self.xlsr, self.sv)
        with self.assertRaisesRegex(ValueError, "coverage"):
            combine(self.panel, self.whisper, self.xlsr, dict(self.sv, scores=self.sv["scores"][:-1]))

    def test_runner_uses_one_pinned_pass_per_recognizer(self):
        import json
        import tempfile
        from pathlib import Path
        from types import SimpleNamespace
        from unittest.mock import patch
        from tools.s1_v33_scores import run

        calls = []
        def fake(cmd, **kwargs):
            calls.append(cmd)
            if cmd[3].endswith("fp32_asr"):
                self.assertEqual(cmd[cmd.index("--ct2-revision") + 1], PINS["whisper"])
                target, blob = cmd[cmd.index("--output") + 1], self.whisper
            elif cmd[3].endswith("xlsr_asr"):
                self.assertIn("--all-labels", cmd)
                self.assertEqual(cmd[cmd.index("--batch-size") + 1], "1")
                self.assertEqual(cmd[cmd.index("--revision") + 1], PINS["xlsr"])
                target, blob = cmd[cmd.index("--output") + 1], self.xlsr
            else:
                self.assertEqual(json.loads(Path(cmd[-3]).read_text())["cpu_threads"], 2)
                target, blob = cmd[-1], self.sv
            Path(target).write_text(json.dumps(blob))
            return SimpleNamespace(returncode=0)

        with tempfile.TemporaryDirectory() as tmp, patch("tools.s1_v33_scores.subprocess.run", fake):
            result = run(self.panel, {"samples": [{}, {}, {}]}, tmp, Path(tmp) / "private", {})
        self.assertEqual(len(calls), 3)
        self.assertEqual(result["cross_asr_denominator_mismatches"], 1)
