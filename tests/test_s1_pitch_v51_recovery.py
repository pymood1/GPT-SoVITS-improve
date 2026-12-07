"""Check pinned selection before a real archive is read."""
import unittest

from tools.s1_v51_neutral_recovery import first_targets


def fixture():
    pairs = []
    for i in (1, 2):
        pairs.append(dict(speaker_id=i, reference={"path": f"ref-{i}.wav"},
                          targets=[dict(speaker_id=i, path=f"target-{i}.wav", pcm_sha256="f"*64),
                                   dict(speaker_id=i, path=f"other-{i}.wav", pcm_sha256="a"*64)]))
    return dict(dataset="kresnik/zeroth_korean", split="test", license="CC-BY-4.0",
                sample_rate=16000, verified_same_speaker=True, revision="b"*40, pairs=pairs)


class V51SelectionTests(unittest.TestCase):
    def test_first_nonreference_target_for_both_speakers(self):
        self.assertEqual(first_targets(fixture()),
                         [("target-1.wav", "f"*64), ("target-2.wav", "f"*64)])

    def test_comparison_uses_second_utterance_and_rejects_content_repeat(self):
        data = fixture()
        self.assertEqual(first_targets(data, 1), [("other-1.wav", "a"*64), ("other-2.wav", "a"*64)])
        data["pairs"][1]["targets"][1]["pcm_sha256"] = "f"*64
        with self.assertRaises(ValueError):
            first_targets(data, 1)

    def test_reject_wrong_license(self):
        data = dict(fixture(), license="unspecified")
        with self.assertRaises(ValueError):
            first_targets(data)

    def test_reject_escape_reference_and_duplicate(self):
        for name in ("../target-1.wav", "ref-2.wav", "target-1.wav"):
            data = fixture()
            data["pairs"][1]["targets"][0]["path"] = name
            with self.assertRaises(ValueError):
                first_targets(data)


if __name__ == "__main__":
    unittest.main()
