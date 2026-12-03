import unittest
from tools.s1_prompt_match import plan_pairs


def row(i, s, text, secs=3.5, phones=40):
    return dict(id=i,speaker_id=s,text=text,decoded_seconds=secs,phone_count=phones)


class Match(unittest.TestCase):
    def test_lock_and_forbid_target_text_or_clip(self):
        targets=[row("t","s","가나다"),row("u","z","라마바")]
        audit=[row("t","s","가나다"),row("copy","s","가 나 다!"),
               row("other-target-text","s","라마바"),row("short","s","짧아요",2.5),
               row("same","s","서로 다른 문장"),row("same2","z","낮에도 바람")]
        cal=[row("far","x","잠이 들어요",4.4,60),row("cross","y","달빛 아래서",3.55,41)]
        p=plan_pairs(targets,audit,cal)
        self.assertEqual(p,plan_pairs(targets[::-1],audit[::-1],cal[::-1]))
        self.assertEqual(p["pairs"][0]["same_id"],"same")
        self.assertEqual(p["pairs"][0]["cross_id"],"cross")
        self.assertEqual(p["omissions"],{"no_matched_cross":1})
        self.assertFalse(p["enough_for_pilot"])

    def test_reject_speaker_leakage(self):
        with self.assertRaisesRegex(ValueError,"speaker"):
            plan_pairs([row("t","s","가나다")],[],[row("c","s","다른말")])
