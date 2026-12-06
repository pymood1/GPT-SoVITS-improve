import unittest
from tools.s1_v53_panel_recovery import REV, SOURCE_SHA, V19_SHA, validate_prior

class V53PriorTests(unittest.TestCase):
    def test_pinned_prior_only(self):
        result = dict(code_sha=SOURCE_SHA, status="completed", actual_cases=432)
        prior = dict(dataset="kresnik/zeroth_korean", split="test", revision=REV,
                     license="CC-BY-4.0", sample_rate=16000, verified_same_speaker=True,
                     pairs=[dict(speaker_id=i, targets=[{}, {}]) for i in ("a", "b")])
        validate_prior(result, prior)
        for forged in (dict(result, code_sha="x"),dict(result, status="failed"),dict(result, actual_cases=1)):
            with self.assertRaises(ValueError):
                validate_prior(forged, prior)
        for forged in (dict(prior, revision="x"), dict(prior, split="train"),
                       dict(prior, pairs=[prior["pairs"][0]]*2)):
            with self.assertRaises(ValueError):
                validate_prior(result, forged)

    def test_v19_uses_its_own_receipt_and_speaker_count(self):
        result = dict(code_sha=V19_SHA, status="completed", actual_cases=112)
        prior = dict(dataset="kresnik/zeroth_korean", split="test", revision=REV,
                     license="CC-BY-4.0", sample_rate=16000, verified_same_speaker=True,
                     pairs=[dict(speaker_id=i, targets=[{}, {}]) for i in ("w", "x", "y", "z")])
        validate_prior(result, prior, sha=V19_SHA, cases=112, speakers=4)
        with self.assertRaises(ValueError):
            validate_prior(result, prior)
        with self.assertRaises(ValueError):
            validate_prior(result, dict(prior, pairs=prior["pairs"][:3]), sha=V19_SHA, cases=112, speakers=4)
