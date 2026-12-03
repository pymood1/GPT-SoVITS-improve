import unittest
from tools.s1_v36_reciprocal import freeze_pairs


def rows(speakers=16):
    return [dict(id=f"{role}-{i}", speaker_id=f"s{i}", text=f"{word} {i}",
                 seconds=duration, decoded_seconds=duration,
                 phone_count=40, pcm_sha256=f"{i*2+j:064x}")
            for i in range(speakers)
            for j,(role,word,duration) in enumerate((("ref","참고 문장",3.5),("target","검증 대상",2.0)))]


class Reciprocal(unittest.TestCase):
    def test_balances_each_physical_reference_across_arms(self):
        f=rows()
        out=freeze_pairs(f, blocked_speakers=set(), blocked_texts=set())
        self.assertTrue(out["eligible"])
        self.assertEqual(len(out["pairs"]),8)
        self.assertEqual(out,freeze_pairs(f[::-1],blocked_speakers=set(),blocked_texts=set()))
        all_ids=[]
        for unit in out["pairs"]:
            a,b=unit["cases"]
            self.assertEqual(a["same_prompt_id"], b["cross_prompt_id"])
            self.assertEqual(b["same_prompt_id"], a["cross_prompt_id"])
            self.assertEqual(len({a["target_id"], b["target_id"],
                                  a["same_prompt_id"], b["same_prompt_id"]}),4)
            all_ids.extend((a["target_id"], b["target_id"], a["same_prompt_id"], b["same_prompt_id"]))
        self.assertEqual(len(set(all_ids)), 32)
        self.assertEqual(len({c["render_seed"] for u in out["pairs"] for c in u["cases"]}),16)

    def test_exclusions_are_hard_before_counting_threshold(self):
        f=rows()
        out=freeze_pairs(f,blocked_speakers={"s0"},blocked_texts={"검 증 대 상 1!"})
        self.assertEqual(len(out["pairs"]),7)
        self.assertFalse(out["eligible"])
        used={v for u in out["pairs"] for c in u["cases"] for k,v in c.items() if k.endswith("_id")}
        self.assertTrue(used.isdisjoint({"ref-0","target-0","ref-1","target-1"}))

    def test_decoded_match_not_metadata_match(self):
        f=rows(2)
        self.assertEqual(len(freeze_pairs(f,blocked_speakers=set(),blocked_texts=set())["pairs"]),1)
        f[2]["decoded_seconds"]=4.10
        out=freeze_pairs(f,blocked_speakers=set(),blocked_texts=set())
        self.assertFalse(out["pairs"])

    def test_reuploaded_audio_cannot_be_used_as_another_clip(self):
        f=rows(2)
        self.assertEqual(len(freeze_pairs(f,blocked_speakers=set(),blocked_texts=set())["pairs"]),1)
        f[2]["pcm_sha256"]=f[0]["pcm_sha256"]
        out=freeze_pairs(f,blocked_speakers=set(),blocked_texts=set())
        self.assertFalse(out["pairs"])
