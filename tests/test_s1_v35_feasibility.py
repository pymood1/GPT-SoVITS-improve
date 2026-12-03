import json
import unittest

from tools.s1_v33_panel import freeze_panel
from tools.s1_v35_feasibility import public_report


def mock_rows(n):
    cal, au = [], []
    for i in range(n):
        cal.append(dict(id=f"private-cross-{i}", speaker_id=f"private-c-{i}",
                        text=f"참고 문장 {i}", seconds=3.5, decoded_seconds=3.5, phone_count=40))
        for role, text in (("t","평가 문장"),("p","같은 화자의 말")):
            au.append(dict(id=f"private-{role}-{i}", speaker_id=f"private-a-{i}",
                           text=f"{text} {i}", seconds=3.5, decoded_seconds=3.5, phone_count=40))
    return cal, au


class Feasibility(unittest.TestCase):
    def test_lock_rejects_unexpected_panel(self):
        cal, aud = mock_rows(16)
        with self.assertRaisesRegex(ValueError, "locked V33"):
            public_report(cal, aud)

    def test_report_omits_ids_waveforms_and_text(self):
        cal, aud = mock_rows(16)
        expected = freeze_panel(cal, aud)["manifest_sha256"]
        out = public_report(cal, aud, expected_digest=expected)
        self.assertEqual(out["matched_pairs"], 16)
        self.assertTrue(out["enough_for_pilot"])
        self.assertFalse(out["synthesis_performed"])
        self.assertFalse(out["training_performed"])
        self.assertNotIn("private-", json.dumps(out, ensure_ascii=False))
        self.assertNotIn("평가 문장", json.dumps(out, ensure_ascii=False))

    def test_uses_decoded_duration_without_replacing_target_panel(self):
        cal, aud = mock_rows(16)
        expected = freeze_panel(cal, aud)["manifest_sha256"]
        for a in aud:
            a["decoded_seconds"] = 2.0
        out = public_report(cal, aud, expected_digest=expected)
        self.assertEqual(out["matched_pairs"], 0)
        self.assertFalse(out["enough_for_pilot"])
        self.assertEqual(out["tested_targets"], 16)
