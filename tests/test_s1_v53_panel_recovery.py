import unittest
from tools.s1_v53_panel_recovery import REV, SOURCE_SHA, V19_SHA, audit_known_history, validate_prior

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

    def test_extra_history_blocks_speakers_text_and_pcm(self):
        def rows(stem):
            return [(stem+"1", stem+"t1", stem+"h1", {"reference"}),
                    (stem+"2", stem+"t2", stem+"h2", {"short_target"}),
                    (stem+"3", stem+"t3", stem+"h3", {"long_target"})]

        groups = {key: rows(key) for key in ("old", "speaker", "text", "pcm", "keep")}
        out = audit_known_history(groups, [({"old"}, set(), set())],
               {"training": ({"speaker"}, {"textt2"}, {"pcmh3"})})
        self.assertEqual(out["bundles_before_extra_exclusions"], 4)
        self.assertEqual(out["bundles_after_extra_exclusions"], 1)
        for dimension in ("speakers", "transcripts", "pcm_hashes"):
            self.assertEqual(out["verified_known_sources"]["training"]
                             ["matching_remaining_"+dimension], 1)

    def test_training_split_is_not_a_test_guard(self):
        result = dict(code_sha=SOURCE_SHA, status="completed", actual_cases=432)
        prior = dict(dataset="kresnik/zeroth_korean", split="train", revision=REV,
                     license="CC-BY-4.0", sample_rate=16000, verified_same_speaker=True,
                     pairs=[dict(speaker_id=i, targets=[{}, {}, {}])
                            for i in range(8)])
        validate_prior(result, prior, speakers=8, targets=3, split="train")
        with self.assertRaises(ValueError):
            validate_prior(result, prior, speakers=8, targets=3)
