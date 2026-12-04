import unittest
from pathlib import Path
import numpy as np
from tools import kaggle_s1_paired_v33 as launch
from tools.s1_v37_native import ARMS, LOCK_SHA, native_pair, decision


class Engine:
    def __init__(self):
        self.calls = []
    def run(self, inputs):
        self.calls.append(inputs)
        yield 48000, np.full(6000, 123, dtype=np.int16)


class Native(unittest.TestCase):
    case = dict(case_id="v37-01", render_seed=88, target={"text": "목표"},
                baseline={"id": "b", "text": "비교"},
                higher_overlap={"id": "h", "text": "일치"})

    def test_native_changes_only_prompt(self):
        e = Engine()
        out = native_pair(e, self.case, {"b": Path("/tmp/b.wav"), "h": Path("/tmp/h.wav")})
        self.assertEqual(set(out), set(ARMS[1:]))
        self.assertEqual(len(e.calls), 2)
        a, b = e.calls
        self.assertEqual({k for k in a if a[k] != b[k]}, {"ref_audio_path", "prompt_text"})
        self.assertEqual(a["seed"], 88)
        self.assertEqual(a["text"], "목표")
        self.assertEqual(out["native_baseline"][1], 48000)
        self.assertAlmostEqual(float(out["native_baseline"][0][0]), 123/32768)

    def test_silent_failure_never_scored(self):
        e = Engine()
        e.run = lambda inp: iter([(16000, np.zeros(16000, dtype=np.int16))])
        with self.assertRaises(ValueError):
            native_pair(e, self.case, {"b": Path("/tmp/b.wav"), "h": Path("/tmp/h.wav")})

    def test_gate_rejects_single_speaker_effect_and_tail_regression(self):
        ids = [f"v37-{i:02}" for i in range(1,9)]
        def report(d, tail=.3):
            a = {k: dict(micro_cer=c, p90_cer=t, catastrophic=0) for k,c,t in
                 (("raw",.01,.2),(ARMS[1],.25,.3),(ARMS[2],.15,tail))}
            r = dict(arms=a, reference_counts=dict.fromkeys(ids, 10), coverage=dict.fromkeys(ARMS,8),
                     pairs={f"{ARMS[1]}_to_{ARMS[2]}":{"case_delta_cer":dict(zip(ids,d))}})
            return dict(recognizers=dict(whisper=r,xlsr=r), cross_asr_denominator_mismatches=0,
                        speaker={f"paired_{ARMS[2]}_minus_{ARMS[1]}_mean":-.005})
        self.assertTrue(decision(report([-.1]*8))["eligible_for_larger_holdout"])
        self.assertFalse(decision(report([-.8]+[0]*7))["eligible_for_larger_holdout"])
        self.assertFalse(decision(report([-.1]*8,.31))["eligible_for_larger_holdout"])

    def test_exact_worker_route(self):
        self.assertIn("tools.s1_v37_worker",
            launch.worker_command(launch.NATIVE_REF_PROFILE, Path("m"), Path("x"), "a"*40))
        self.assertEqual(len(LOCK_SHA),64)

    def test_scoring_integration_checks_new_labels(self):
        from hashlib import sha256
        from tools.s1_v33_panel import _encode
        from tools.s1_v33_scores import BACKENDS, PINS, combine
        from tools.s1_v37_native import panel_from_lock
        cases = [dict(case_id=f"v37-{i:02d}") for i in range(1,9)]
        panel = dict(cases=cases)
        panel["manifest_sha256"] = sha256(_encode(panel)).hexdigest()
        scores = [dict(text_index=i, reference_index=i, label=a, char_errors=e, char_count=10)
                  for i in range(1,9) for a,e in zip(ARMS,(0,3,1))]
        asrs = [dict(backend=BACKENDS[k], revision=PINS[k], scores=scores) for k in ("whisper","xlsr")]
        sv = [dict(row, speaker_cosine=.8) for row in scores]
        aggregate = combine(panel, *asrs, dict(backend="cuda_fp32", scores=sv), arms=ARMS)
        self.assertTrue(decision(aggregate)["eligible_for_larger_holdout"])
        with self.assertRaises(ValueError):
            panel_from_lock([], dict(eligible=True, units=cases, manifest_sha256=LOCK_SHA))

    def test_preloaded_renderer_uses_its_actual_frontend_without_isolation_shim(self):
        from tools.s1_v37_feasibility import select_frontend
        class AlreadyLoaded:
            pass
        def must_not_call():
            raise AssertionError("The CPU-only shim rejects an already-imported renderer")
        self.assertIs(select_frontend(AlreadyLoaded, must_not_call), AlreadyLoaded)
        self.assertIs(select_frontend(None, lambda: AlreadyLoaded), AlreadyLoaded)

    def test_worker_exports_only_fixed_diagnostic_fields(self):
        from tempfile import TemporaryDirectory
        from tools.s1_v37_worker import record_failure
        with TemporaryDirectory() as td:
            p = Path(td) / "v37-worker-diagnostic.json"
            record_failure(p, "panel_lock", RuntimeError("private transcript"))
            self.assertEqual(launch.safe_v37_diagnostic(p), dict(phase="panel_lock", kind="RuntimeError"))
            p.write_text('{"phase":"panel_lock","kind":"RuntimeError","text":"private"}')
            self.assertIsNone(launch.safe_v37_diagnostic(p))
