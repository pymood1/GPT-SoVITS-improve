import unittest

from tools.s1_v33_panel import freeze_panel


def row(id_, speaker, text, phones=30):
    return dict(id=id_, speaker_id=speaker, text=text, phone_count=phones)


class FreezePanel(unittest.TestCase):
    def setUp(self):
        self.cal = [row("ref", "cal", "연구 참조 문장")]
        self.audit = [
            row("short", "a", "하늘이 맑아요"),
            row("alt", "a", "창문을 열어 주세요", 55),
            row("mid", "b", "오늘은 바람이 많이 불어요", 60),
            row("other", "c", "좋은 하루"),
        ]

    def test_order_independence_unique_speakers_and_both_bands(self):
        x = freeze_panel(self.cal, self.audit, limit=3)
        self.assertEqual(x, freeze_panel(self.cal, self.audit[::-1], limit=3))
        self.assertEqual(len(x["cases"]), 3)
        self.assertEqual(len({c["target"]["speaker_id"] for c in x["cases"]}), 3)
        self.assertEqual(set(x["phone_bands"]), {"40", "80"})
        self.assertTrue(all(c["prompt"]["id"] == "ref" for c in x["cases"]))
        self.assertTrue(all(c["s1_seed"] != c["render_seed"] for c in x["cases"]))

    def test_collisions_excluded_before_lock(self):
        x = freeze_panel(self.cal, self.audit + [
            row("bad-sp", "cal", "다른 문장"),
            row("bad-text", "d", "연구 참조 문장!"),
            row("dup-a", "e", "서로 같은 문장"),
            row("dup-b", "f", "서로같은문장"),
        ])
        self.assertEqual(x["exclusions"], {"cal_speaker": 1, "cal_text": 1, "audit_text_duplicate": 2})
        self.assertEqual(len(x["cases"]), 3)

    def test_invalid_inputs_fail_closed(self):
        for audit in ([], self.audit + self.audit[:1],
                      [row("bad", "a", "가나다", 0)]):
            with self.subTest(audit=audit), self.assertRaises(ValueError):
                freeze_panel(self.cal, audit)
        with self.assertRaises(ValueError):
            freeze_panel([], self.audit)
        with self.assertRaises(ValueError):
            freeze_panel(self.cal, self.audit, limit=17)

    def test_does_not_read_outcomes(self):
        x = freeze_panel(self.cal, self.audit)
        noisy = [dict(z, char_errors=100, predicted_text="wrong") for z in self.audit]
        self.assertEqual(x, freeze_panel(self.cal, noisy))


class PairedReport(unittest.TestCase):
    def setUp(self):
        from tools.s1_v33_panel import summarize_asr
        self.summarize = summarize_asr
        self.panel = freeze_panel([row("ref", "cal", "참조 문장")],
                                  [row("a", "a", "한 문장"), row("b", "b", "두 문장")])
        self.scores = [
            dict(case_id=c["case_id"], arm=arm, char_errors=i + j, char_count=4)
            for i, c in enumerate(self.panel["cases"])
            for j, arm in enumerate(("raw", "oracle", "native"))
        ]

    def test_identity_pairing_and_aggregate(self):
        report = self.summarize(self.panel, self.scores[::-1])
        self.assertEqual(report["coverage"], {"raw": 2, "oracle": 2, "native": 2})
        self.assertEqual(report["arms"]["native"]["micro_cer"], 5 / 8)
        self.assertEqual(report["arms"]["native"]["catastrophic"], 2)
        self.assertEqual(report["pairs"]["oracle_to_native"]["mean_delta_cer"], .25)
        self.assertEqual(report["pairs"]["raw_to_oracle"]["worsened"], 2)

    def test_missing_duplicate_or_denominator_mismatch_is_not_aggregated(self):
        for scores in (self.scores[1:], self.scores + self.scores[:1],
                       [dict(self.scores[0], char_count=5)] + self.scores[1:]):
            with self.subTest(scores=scores), self.assertRaises(ValueError):
                self.summarize(self.panel, scores)

    def test_refuses_mutated_manifest(self):
        self.panel["cases"][0]["target"]["text"] = "다른 문장"
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            self.summarize(self.panel, self.scores)
