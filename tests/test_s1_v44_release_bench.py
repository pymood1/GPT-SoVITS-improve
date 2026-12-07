import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile

from tools.kaggle_s1_paired_v33 import BENCH_PROFILE,worker_command
from tools.s1_pilot_registry import load, validate
from tools.s1_v44_release_bench import (ARMS,BUNDLE,BUNDLE_KERNEL,CASE_COUNT,MODELS,
                                       RELEASE,S1_FILE,S2_FILE,SEEDS,compare_recognizer,
                                       extract_release_s2)


class ReleaseBenchTests(unittest.TestCase):
    def test_exact_release_archive_extracts_only_weights(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            p=root/BUNDLE_KERNEL/BUNDLE
            p.parent.mkdir()
            payload=b"simulation not a checkpoint"
            h=hashlib.sha256(payload).hexdigest()
            with ZipFile(p,"w") as z:
                z.writestr("V5dev-practical/manifest.json",json.dumps(dict(git_commit=RELEASE,
                    version="v5dev",default_mean=False,sha256={S1_FILE:"s1",S2_FILE:h})))
                z.writestr("V5dev-practical/"+S2_FILE,payload)
                z.writestr("V5dev-practical/reference-2.wav",b"do not extract")
            dest=root/"selected.pth"
            result=extract_release_s2(root,dest,"s1",exact_size=p.stat().st_size)
            self.assertEqual(result["v1_s2_sha256"],h)
            self.assertEqual(dest.read_bytes(),payload)
            self.assertEqual(set(q.name for q in root.iterdir()),{BUNDLE_KERNEL,"selected.pth"})
            with self.assertRaisesRegex(ValueError,"shared stock"):
                extract_release_s2(root,root/"bad.pth","wrong",exact_size=p.stat().st_size)

    def test_counts_and_per_seed_never_mix_conditions(self):
        self.assertEqual(len(SEEDS),10)
        case=dict(coverage=dict.fromkeys(ARMS,CASE_COUNT),reference_counts=dict(a=10,b=10,c=10,d=10),
                  arms={a:dict(micro_cer=.10 if a.startswith("v1") else .20,p90_cer=.25,catastrophic=0)
                        for a in ARMS},
                  pairs={f"stock_{s}_to_v1_{s}":dict(improved=3,tied=1,worsened=0) for s in SEEDS})
        result=compare_recognizer(case)
        self.assertEqual(result["pooled_counts"],dict(stock=[80,400],v1=[40,400]))
        self.assertEqual([x["seed"] for x in result["per_seed"]],list(SEEDS))

    def test_registry_release_route_is_pinned(self):
        self.assertTrue(any("gpt-sovits-research-45733209444" in x for x in load()[BENCH_PROFILE]["extra_sources"]))
        self.assertIn("tools.s1_v44_release_worker",worker_command(BENCH_PROFILE,"m","e","c"))
        r=dict(profile=BENCH_PROFILE,code_sha="a"*40,source_kernel="pymood1/gpt-sovits-s1-next-46582762591")
        self.assertEqual(validate(r,"a"*40),(False,False))
        with self.assertRaises(ValueError):
            validate(r,"b"*40)
