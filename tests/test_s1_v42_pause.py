import unittest

import numpy as np

from tools.s1_v42_pause import frozen_masks, pcm_sha, score_reference

S = 48000


def fixture():
    t = np.arange(3*S)/S
    rng = np.random.default_rng(56)
    x = (.15*np.sin(2*np.pi*214*t))*((t<.7)|(t>2.1))
    x += (.004*np.sin(2*np.pi*11197*t))*((t>.79)&(t<.99))
    x += rng.normal(0,.00004, len(x))
    x[-9600:] = 0
    return np.round(x*32768).astype(np.int16)


def labels():
    return [(0,33600,"speech"),(38000,49000,"breath_or_phone"),(51000,70500,"confirmed_pause"),
            (72000,80000,"uncertain"),(83000,87800,"confirmed_pause"),(102000,130000,"speech"),
            (134400,144000,"inserted_padding")]


class TestV42Pause(unittest.TestCase):
    def test_excludes_padding_breath_and_short_regions(self):
        x=fixture()
        active, quiet, cov = frozen_masks(x, labels(), expected_pcm_sha=pcm_sha(x))
        self.assertEqual(cov, {"kept_confirmed_intervals": 1, "too_short_intervals": 1})
        self.assertFalse((active & quiet).any())
        self.assertFalse(quiet[:51000+2880].any())
        self.assertFalse(quiet[70500-2880:].any())
        self.assertEqual(int(quiet.sum()), 19500-5760)

    def test_no_fallback_to_minimal_rms_or_padding(self):
        x=fixture()
        skip=[r for r in labels() if r[2]!="confirmed_pause"]
        with self.assertRaisesRegex(ValueError,"No confirmed"):
            score_reference(x,skip,expected_pcm_sha=pcm_sha(x))
        with self.assertRaisesRegex(ValueError,"interior"):
            frozen_masks(x,skip[:-1]+[(134400,144000,"confirmed_pause")],expected_pcm_sha=pcm_sha(x))
        with self.assertRaisesRegex(ValueError,"reference PCM"):
            frozen_masks(np.roll(x,1),labels(),expected_pcm_sha=pcm_sha(x))

    def test_confirmed_pause_with_no_following_speech_is_an_edge(self):
        x=fixture()
        only_earlier = [row for row in labels() if row[0]!=102000]
        with self.assertRaisesRegex(ValueError,"both sides"):
            frozen_masks(x,only_earlier,expected_pcm_sha=pcm_sha(x))

    def test_labels_fixed_while_noise_does_not_run_selection(self):
        x=fixture()
        r=score_reference(x,labels(),expected_pcm_sha=pcm_sha(x))
        y=x.copy()
        y[53880:67620] += np.round(12*np.sin(2*np.pi*9300*np.arange(13740)/S)).astype(np.int16)
        o=score_reference(y,labels(),expected_pcm_sha=pcm_sha(y))
        self.assertEqual(r["coverage"],o["coverage"])
        self.assertGreater(o["metrics"]["floor_hf_p90_drel"]-r["metrics"]["floor_hf_p90_drel"],15.)
