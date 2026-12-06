import unittest
from types import SimpleNamespace

from tools.v50_stock_stage_probe import EXPECTED, trace_one, trace_stock


class CUDAFixture:
    def __init__(self):
        self.tick = 0
        self.syncs = 0

    def current_stream(self, dev):
        return "fixture"

    def synchronize(self, dev):
        self.syncs += 1

    def clock(self):
        self.tick += 1
        return self.tick / 1000

    def Event(self, *, enable_timing):
        outer = self
        class Event:
            def record(self, stream):
                assert stream == "fixture"
                self.tick = outer.clock()
                self.fences = outer.syncs
            def elapsed_time(self, other):
                assert outer.syncs == 2
                assert self.fences == other.fences == 1
                return (other.tick - self.tick) * 1000
        return Event()


class ProbeTests(unittest.TestCase):
    def setUp(self):
        self.cuda = CUDAFixture()
        self.call = lambda x: x+1
        self.scope = SimpleNamespace(**{key:self.call for key in EXPECTED})
        self.targets = {key:(self.scope, key) for key in EXPECTED}

    def render(self):
        value = 0
        for label, count in EXPECTED.items():
            for _ in range(count):
                value = getattr(self.scope, label)(value)
        return value

    def trace(self, fn):
        return trace_one(fn, self.targets, cuda=self.cuda, device="fixture", clock=self.cuda.clock)

    def test_outputs_unchanged_fences_outside_and_hooks_restored(self):
        value, row = self.trace(self.render)
        self.assertEqual(value, sum(EXPECTED.values()))
        self.assertEqual(self.cuda.syncs, 2)
        self.assertEqual({k: v["calls"] for k, v in row["stages"].items()}, EXPECTED)
        self.assertGreater(row["wall_ms"], row["stages"]["s2_diffusion"]["host_interval_ms"])
        self.assertGreater(row["cuda_interval_ms"], row["stages"]["s2_diffusion"]["cuda_interval_ms"])
        self.assertTrue(all(getattr(self.scope, k) is self.call for k in self.targets))

    def test_missing_stage_is_rejected_and_hooks_restored(self):
        with self.assertRaisesRegex(ValueError, "call count"):
            self.trace(lambda: self.scope.vocoder(1))
        self.assertIs(self.scope.vocoder, self.call)

    def test_exception_is_not_swallowed_and_hooks_restored(self):
        def broken(_):
            raise TypeError("fixture")
        self.scope.vocoder = broken
        with self.assertRaises(TypeError):
            self.trace(self.render)
        self.assertIs(self.scope.vocoder, broken)
        self.assertIs(self.scope.s1_semantic, self.call)

    def test_runtime_dispatch_alias_does_not_retain_wrapper(self):
        model = SimpleNamespace(infer_panel_naive_batched=self.call, infer_panel=self.call)
        eng = SimpleNamespace(
            text_preprocessor=SimpleNamespace(preprocess=self.call),
            t2s_model=SimpleNamespace(model=model),
            vits_model=SimpleNamespace(decode_encp=self.call),
            _reference_mel=self.call, vocoder=SimpleNamespace(forward=self.call),
            audio_postprocess=self.call,
        )
        mod = SimpleNamespace(synthesize_v5_mel=self.call)

        def run():
            model.infer_panel = model.infer_panel_naive_batched
            for call in (model.infer_panel, eng.text_preprocessor.preprocess,
                         eng.vits_model.decode_encp, eng.vits_model.decode_encp,
                         eng._reference_mel, mod.synthesize_v5_mel, eng.vocoder.forward,
                         eng.audio_postprocess):
                call(1)
            return b"pcm"

        raw, _ = trace_stock(eng, mod, run, cuda=self.cuda, device="fixture",
                             clock=self.cuda.clock)
        self.assertEqual(raw, b"pcm")
        self.assertIs(model.infer_panel, self.call)
        self.assertIs(model.infer_panel_naive_batched, self.call)

    def test_nested_labels_rejected(self):
        self.scope.vocoder = lambda x: self.scope.s2_diffusion(x)
        with self.assertRaisesRegex(ValueError, "nested"):
            self.trace(self.render)


if __name__ == "__main__":
    unittest.main()
