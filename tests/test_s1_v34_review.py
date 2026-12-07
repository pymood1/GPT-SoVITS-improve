import unittest
from tools.s1_v34_review import compare


def result():
    arms = ("raw", "oracle", "oracle_gain")
    ids = [f"v33-{i:02}" for i in range(1, 17)]
    scores = {}
    for name, counts in (("whisper", (13,72,60)), ("xlsr", (66,106,99))):
        scores[name] = {
            "coverage": dict.fromkeys(arms,16),
            "reference_counts": dict.fromkeys(ids,12),
            "arms": {a:dict(micro_cer=e/192,p90_cer=.5,catastrophic=2) for a,e in zip(arms,counts)},
            "pairs":{"oracle_to_oracle_gain":{"case_delta_cer":{i: (-1/12 if j < counts[1]-counts[2] else 0) for j,i in enumerate(ids)}}},
        }
    return dict(profile="public-ko-oracle-gain-v34", code_sha="861c9a2c72394aac8eb3e52bf6e53e9f4a9e9f31",
        status="completed", actual_cases=16, training_performed=False,
        panel=dict(manifest_sha256="c7751e2cec9105633c6429a1ba08af205d2f2adc8819402c8f51be4b8f8451e7"),
        scoring=dict(recognizers=scores,speaker=dict(paired_oracle_gain_minus_oracle_mean=-.01),
                     cross_asr_denominator_mismatches=0),
        gain_audit=[dict(case_id=i, token_frames=100, agreement=.5) for i in ids])


class Review(unittest.TestCase):
    def test_control_parity_and_joint_directions(self):
        x=compare(result())
        self.assertTrue(x["v33_control_aggregates_reproduced"])
        self.assertEqual(x["joint_direction"]["both_improved"],7)
        self.assertEqual(x["token_frame_agreement"],.5)
        self.assertEqual(x["recognizers"]["whisper"]["gain_error_change"],-12)

    def test_control_drift_is_reported_and_bad_provenance_rejected(self):
        r=result()
        r["scoring"]["recognizers"]["whisper"]["arms"]["raw"]["micro_cer"]=12/192
        self.assertFalse(compare(r)["v33_control_aggregates_reproduced"])
        r["panel"]["manifest_sha256"]="changed"
        with self.assertRaisesRegex(ValueError,"manifest"):
            compare(r)
