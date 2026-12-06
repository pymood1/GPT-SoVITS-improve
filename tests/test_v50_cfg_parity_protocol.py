import unittest
from copy import deepcopy

from tools.kaggle_s1_stock_v5dev_exact_v50 import CFG_PROFILE, SOURCE_KERNEL, validate_cfg_receipt, validate_request
from tools.v50_cfg_parity_protocol import Sample, benchmark_cfg
from tools.v50_stock_render_probe import fail_enum


class CfgParityTests(unittest.TestCase):
    def fixture(self, corrupt=None):
        calls = []
        def render(label, seed, mode):
            calls.append((label,seed,mode))
            reuse = mode != "stock"
            pcm = b"\x00\x01"
            rng = b"rng"
            hits = 736 if reuse else 0
            if corrupt == "pcm" and mode == "reuse":
                pcm = b"\x00\x02"
            if corrupt == "rng" and mode == "reuse":
                rng = b"others"
            if corrupt == "audit" and mode == "audit":
                pcm = b"\x00\x02"
            if corrupt == "hits" and mode == "reuse":
                hits -= 1
            if corrupt == "stock" and seed == 2027 and mode == "stock":
                if calls.count((label,seed,mode)) > 1:
                    pcm = b"\x00\x06"
            return Sample(pcm, rng, b"cuda", 9. if mode=="audit" else (1.75 if reuse else 2.),
                          1, hits, 32 if reuse else 0, 0)
        result = benchmark_cfg(render)
        self.assertEqual(len(calls),20)
        for label in ("short","medium"):
            modes = [m for c,_,m in calls if c == label]
            self.assertEqual(modes.count("audit"),1)
            self.assertEqual(modes.count("reuse"),3)
            self.assertEqual(modes.count("stock"),6)
        return result

    def test_receipt_excludes_audit_timing_and_metadata(self):
        validate_request(dict(profile=CFG_PROFILE,code_sha="a"*40,source_kernel=SOURCE_KERNEL))
        result=self.fixture()
        self.assertEqual(result["short"]["paired_savings_ms"],250)
        self.assertEqual(result["medium"]["reuse_median_seconds"],1.75)
        receipt=dict(status="completed",stage="finished",last_passed_stage="cfg_compare",
                     cfg_only=True,results=result)
        self.assertEqual(validate_cfg_receipt(receipt), receipt)
        for name,value in (("raw_pcm","private"),("min_hits",5),("pcm_exact_pairs",2),
                           ("max_savings_ms", float("nan")),("rng_exact_pairs",True)):
            bad=deepcopy(receipt)
            bad["results"]["short"][name]=value
            with self.assertRaises(ValueError):
                validate_cfg_receipt(bad)

    def test_rejections_are_bounded_enum(self):
        for mode,error in (("pcm","cfg_pcm_mismatch"),("stock","stock_repeat_unstable"),
                           ("rng","cfg_rng_or_chunk_mismatch"),("audit","cfg_pcm_mismatch"),
                           ("hits","cfg_hits_incomplete")):
            with self.subTest(mode=mode), self.assertRaises(ValueError) as ctx:
                self.fixture(mode)
            kind=fail_enum(ctx.exception)
            self.assertEqual(kind,error)
            row=dict(status="failed",stage="cfg_compare",cfg_only=True,failure_kind=kind)
            self.assertEqual(validate_cfg_receipt(row),row)
        self.assertEqual(fail_enum(ValueError("CFG projection input audit mismatch")),
                         "cfg_projection_input_mismatch")


if __name__=="__main__":
    unittest.main()
