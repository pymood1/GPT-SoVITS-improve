import unittest
from copy import deepcopy

from tools.assess_v50_cfg_t4 import PILOT_RUNTIME, assess
from tools.kaggle_s1_stock_v5dev_exact_v50 import CFG_PROFILE


class AssessTests(unittest.TestCase):
    def receipt(self):
        def case(base,deltas):
            lo,md,hi = deltas
            return dict(audit_exact=True,audit_hits=736,stock_repeat_exact=True,pcm_exact_pairs=3,
                        rng_exact_pairs=3,min_hits=736,max_hits=1472,stock_median_seconds=base,
                        reuse_median_seconds=base-md/1000,paired_savings_ms=md,
                        min_savings_ms=lo,max_savings_ms=hi,faster_pairs=sum(x>0 for x in deltas))
        return dict(status="completed",stage="finished",code_sha="a"*40,profile=CFG_PROFILE,
                    speed_code_sha=PILOT_RUNTIME,training_performed=False,logical_gpu_count=1,
                    host_t4_count=2,host_gpu_count=2,probe_exit_code=0,
                    cfg_comparison=dict(status="completed",stage="finished",last_passed_stage="cfg_compare",
                        cfg_only=True,results=dict(short=case(10.,(550.,650.,750.)),
                                                  medium=case(20.,(500.,1200.,1600.)))))

    def test_real_signal_replication_only(self):
        r=assess(self.receipt(),pinned_worker="a"*40)
        self.assertEqual(r["decision"],"replicate_both_not_a_release_decision")
        self.assertTrue(r["does_not_authorize_default"])
        self.assertEqual(r["verified_pcm_pairs"],6)
        self.assertEqual(r["by_target"]["short"]["sorted_paired_differences_ms"],[550.,650.,750.])
        self.assertEqual(r["by_target"]["short"]["speed_signal_threshold_ms"],500.)

    def test_median_hides_regression_and_tiny_changes_not_counted(self):
        src=self.receipt()
        s=src["cfg_comparison"]["results"]["short"]
        s.update(min_savings_ms=-50.,faster_pairs=2)
        r=assess(src,pinned_worker="a"*40)
        self.assertEqual(r["decision"],"workload_specific_signal_only")
        src["cfg_comparison"]["results"]["medium"].update(min_savings_ms=100.,paired_savings_ms=201.,max_savings_ms=900.)
        self.assertEqual(assess(src,pinned_worker="a"*40)["decision"],"no_clear_speed_signal")

    def test_exact_identity_receipt_and_signs_required(self):
        src=self.receipt()
        for k,v in (("status","failed"),("speed_code_sha","1"*40),("code_sha","0"*40),
                    ("host_gpu_count",True),("logical_gpu_count",2),("probe_exit_code",True)):
            with self.subTest(k=k), self.assertRaises(ValueError):
                assess(dict(src,**{k:v}),pinned_worker="a"*40)
        for k,v in (("faster_pairs",2),("audit_exact",False),("pcm_exact_pairs",2)):
            bad=deepcopy(src)
            bad["cfg_comparison"]["results"]["short"][k]=v
            with self.subTest(k=k), self.assertRaises(ValueError):
                assess(bad,pinned_worker="a"*40)

    def test_no_hardware_extrapolation_in_report(self):
        r=assess(self.receipt(),pinned_worker="a"*40)
        self.assertEqual(r["primary_scope"],"one T4, one reference, three shared seeds, two texts")


if __name__=="__main__":
    unittest.main()
