import unittest

from tools.s1_v38_scores import ARMS, analyze


class Factorial(unittest.TestCase):
    def fixture(self):
        ids = [f"v37-{i:02d}" for i in range(1, 9)]
        errs = dict(zip(ARMS, (2,5,4,3,1)))
        pairs = {f"{a}_to_{b}": dict(case_delta_cer=dict.fromkeys(ids,(errs[b]-errs[a])/10))
                 for a,b in zip(ARMS,ARMS[1:])}
        r = dict(reference_counts=dict.fromkeys(ids,10), coverage=dict.fromkeys(ARMS,8),
                 arms={a: dict(micro_cer=e/10) for a,e in errs.items()}, pairs=pairs)
        return dict(recognizers={"whisper":r,"xlsr":r}, cross_asr_denominator_mismatches=0)

    def test_counts_and_all_contrasts(self):
        scored = analyze(self.fixture())
        w = scored["by_recognizer"]["whisper"]
        self.assertEqual(w["total_edits"], dict(zip(ARMS,(16,40,32,24,8))))
        d = {k:v["delta_edits"] for k,v in w["contrasts"].items()}
        self.assertEqual(d, dict(s1_at_s2_base=-8,s1_at_s2_high=-16,s2_at_s1_base=-16,
                                 s2_at_s1_high=-24,interaction=-8))
        self.assertEqual(scored["cross_recognizer_directions"]["s2_at_s1_high"]["both_improved"],8)

    def test_invalid_coverage_or_denominator_fails(self):
        x = self.fixture()
        x["recognizers"]["whisper"]["coverage"]["raw"] = 7
        with self.assertRaises(ValueError):
            analyze(x)
        x = self.fixture()
        x["cross_asr_denominator_mismatches"] = 1
        with self.assertRaises(ValueError):
            analyze(x)

    def test_dispatch_uses_factorial_only_for_v38(self):
        from pathlib import Path
        from tools import kaggle_s1_paired_v33 as launch
        args = (Path("meta"), Path("out"), "a"*40)
        cmd = launch.worker_command(launch.NATIVE_BOUNDARY_PROFILE, *args)
        self.assertIn("tools.s1_v37_worker", cmd)
        self.assertEqual(cmd[-1],"--factorial")
        self.assertNotIn("--factorial",launch.worker_command(launch.NATIVE_REF_PROFILE,*args))
