import unittest
from tools.s1_v34_gain import GAIN_ARMS, confirm_panel, training_style_gain


class GainTreatment(unittest.TestCase):
    def test_uses_repo_amplitude_formula(self):
        for peak in (.01, .4, .95, 2.2):
            with self.subTest(peak=peak):
                expected = (.95 * .5 + .5 * peak) * 1145.14
                self.assertAlmostEqual(peak * training_style_gain(peak), expected)

    def test_guards_invalid_peaks(self):
        for peak in (float("nan"), float("inf"), 0., -1., 2.21, 1e-9):
            with self.subTest(peak=peak), self.assertRaises(ValueError):
                training_style_gain(peak)

    def test_panel_change_fails_closed(self):
        with self.assertRaisesRegex(ValueError, "panel"):
            confirm_panel({"manifest_sha256": "different", "cases": list(range(16))})
        self.assertEqual(GAIN_ARMS, ("raw", "oracle", "oracle_gain"))

    def test_variant_label_is_not_misreported_as_native(self):
        from tools.s1_v33_panel import freeze_panel
        from tools.s1_v33_scores import PINS, combine
        cal = [dict(id="ref", speaker_id="a", text="참고 문장", phone_count=30)]
        aud = [dict(id="target", speaker_id="b", text="목표 문장", phone_count=30)]
        panel = freeze_panel(cal, aud)
        scores = [dict(label=a, reference_index=1, text_index=1, char_errors=e, char_count=6,
                       speaker_cosine=.8) for a,e in zip(GAIN_ARMS,(1,4,2))]
        got = combine(panel, dict(backend="ct2_cuda_float32", revision=PINS["whisper"], scores=scores),
                      dict(backend="xlsr_cuda_fp32", revision=PINS["xlsr"], scores=scores),
                      dict(backend="cuda_fp32", scores=scores), arms=GAIN_ARMS)
        self.assertIn("oracle_to_oracle_gain", got["recognizers"]["whisper"]["pairs"])
        self.assertNotIn("native", got["recognizers"]["whisper"]["arms"])
        self.assertEqual(got["speaker"]["paired_oracle_gain_minus_oracle_mean"], 0)
