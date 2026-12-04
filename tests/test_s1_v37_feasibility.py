import unittest
from hashlib import sha256

from tools.s1_v37_feasibility import SEED, choose, coverage, public_report
from tools.s1_v36_reciprocal import _digest


def row(k, speaker="one", seq=(1, 2, 3, 4), secs=3.5):
    return dict(id=k, speaker_id=speaker, text="한국말" + k, phone_ids=seq, seconds=secs,
                decoded_seconds=secs, pcm_sha256=sha256(k.encode()).hexdigest())


def rows():
    result = []
    for s in map(str, range(8)):
        target = row(s+"t", s, secs=1.5)
        refs = sorted([s+x for x in "abc"], key=lambda x: _digest(SEED, "reference", target["id"], x))
        result.extend((target, row(refs[0], s, (5, 6, 7, 8)),
                       row(refs[1], s, (1, 2, 3, 8)), row(refs[2], s, (9, 10, 11, 12))))
    return result


class Feasibility(unittest.TestCase):
    def test_coverage(self):
        self.assertEqual(coverage((1, 2, 1, 2), (1, 2)), .5)
        self.assertEqual(coverage((1,), (1,)), 0)

    def test_deterministic_locks_independent_speakers(self):
        rr = rows()
        result = choose(rr, blocked_speakers=(), blocked_texts=(), blocked_pcm=())
        self.assertEqual(result, choose(reversed(rr), blocked_speakers=(), blocked_texts=(), blocked_pcm=()))
        self.assertTrue(result["eligible"])
        self.assertEqual(len(result["units"]), 8)
        by_id = {r["id"]: r for r in rr}
        for u in result["units"]:
            a, b, c = [by_id[u[k]] for k in ("target_id", "baseline_id", "higher_overlap_id")]
            self.assertEqual(a["speaker_id"], b["speaker_id"])
            self.assertEqual(a["speaker_id"], c["speaker_id"])
            self.assertGreaterEqual(coverage(a["phone_ids"], c["phone_ids"]) -
                                    coverage(a["phone_ids"], b["phone_ids"]), .10)
        self.assertEqual(public_report(result, measured_rows=len(rr), old_v36_speakers=16)["units"], 8)

    def test_exclusions_and_deduplication(self):
        rr = rows()
        base = dict(blocked_speakers=(), blocked_texts=(), blocked_pcm=())
        for change in (dict(blocked_speakers={"0"}), dict(blocked_texts={"한국말0t"}),
                       dict(blocked_pcm={rr[0]["pcm_sha256"]})):
            self.assertFalse(choose(rr, **(base | change))["eligible"])
        ref = rr[2]
        ref["pcm_sha256"] = rr[0]["pcm_sha256"]
        self.assertFalse(choose(rr, **base)["eligible"])

    def test_duration_matching_and_duplicate_clips_fail(self):
        rr = rows()
        base = dict(blocked_speakers=(), blocked_texts=(), blocked_pcm=())
        rr[1]["seconds"] = rr[1]["decoded_seconds"] = 4.4
        rr[2]["seconds"] = rr[2]["decoded_seconds"] = 3.2
        rr[3]["seconds"] = rr[3]["decoded_seconds"] = 3.2
        self.assertFalse(choose(rr, **base)["eligible"])
        with self.assertRaises(ValueError):
            choose(rr + rr[:1], **base)
