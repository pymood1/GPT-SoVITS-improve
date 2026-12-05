from pathlib import Path
import unittest

from tools import kaggle_s1_paired_v33 as launch
from tools.s1_v39_panel import CASE_IDS, LOCK_SHA, SOUND_SHA, materialize_panel
from tools.s1_v39_seoul_segments import key
from tools.s1_v38_scores import ARMS,analyze


def fake():
    cases=[]
    observed=[]
    for i,cid in enumerate(CASE_IDS):
        ids=[f"{cid}:{k}" for k in ("t","b","h")]
        for j,k in enumerate(ids):
            observed.append(dict(id=k,text="공개 아닌 테스트",speaker_id=f"speaker-{i}",part=j+1,
                                 norm=f"{i}n{j}",pcm_sha256=f"{i}p{j}",phone_ids=list(range(10)),
                                 pool_role="target" if not j else "reference"))
        cases.append(dict(case_id=cid,render_seed=i+1,target_id=ids[0],
                          baseline_id=ids[1],higher_overlap_id=ids[2]))
    return observed,dict(eligible=True,cases=cases,manifest_sha256=key(cases))


class FreshPanel(unittest.TestCase):
    def test_exact_lock_and_recording_constraints(self):
        rows,lock=fake()
        with self.assertRaises(ValueError):
            materialize_panel(rows,lock)
        out=materialize_panel(rows,lock,expected=lock["manifest_sha256"])
        self.assertEqual(tuple(r["case_id"] for r in out["cases"]),CASE_IDS)
        self.assertEqual(out["sound_archive_sha256"],SOUND_SHA)
        self.assertEqual(len(LOCK_SHA),64)
        self.assertNotIn("pcm_sha256",repr(out))
        rows[1]["part"]=rows[0]["part"]
        with self.assertRaises(ValueError):
            materialize_panel(rows,lock,expected=lock["manifest_sha256"])

    def test_launcher_routes_exact_seoul_worker(self):
        c=launch.worker_command(launch.SEOUL_PROFILE,Path("meta"),Path("out"),"a"*40)
        self.assertIn("tools.s1_v39_worker",c)
        self.assertEqual(Path(c[-1]).name,"seoul")
        self.assertNotIn("--factorial",c)

    def test_scoring_keeps_five_arms_and_seoul_labels(self):
        errs=dict(zip(ARMS,(2,5,4,3,1)))
        r=dict(reference_counts=dict.fromkeys(CASE_IDS,10),coverage=dict.fromkeys(ARMS,8),
               arms={a:dict(micro_cer=e/10) for a,e in errs.items()},
               pairs={f"{a}_to_{b}":dict(case_delta_cer=dict.fromkeys(CASE_IDS,(errs[b]-errs[a])/10))
                      for a,b in zip(ARMS,ARMS[1:])})
        report=dict(recognizers=dict(whisper=r,xlsr=r),cross_asr_denominator_mismatches=0)
        d=analyze(report,case_ids=CASE_IDS)
        self.assertEqual(d["by_recognizer"]["whisper"]["contrasts"]["s1_at_s2_base"]["delta_edits"],-8)
        self.assertFalse(d["production_approved"])
        with self.assertRaises(ValueError):
            analyze(report)
