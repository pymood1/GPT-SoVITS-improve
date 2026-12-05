import unittest

from tools.stock_v5dev_stages import capture_stages, summarize_stages


class Component:
    def __init__(self):
        self.cfm = type("Cfm", (), {"inference": lambda self: None})()

    def preprocess(self):
        return "frontend"

    def infer_panel_naive_batched(self):
        return "s1"

    def decode_encp(self, codes, text, refer, ge=None, speed=1):
        return codes, object() if ge is None else ge

    def forward(self):
        return b"pcm"


class Engine:
    def __init__(self):
        self.text_preprocessor = Component()
        self.t2s_model = type("S1", (), {"model": Component()})()
        self.vits_model = Component()
        self.vocoder = Component()

    def _reference_mel(self):
        return None

    def audio_postprocess(self, pcm):
        return pcm

    def empty_cache(self):
        return None

    def render(self):
        try:
            self.text_preprocessor.preprocess()
            ar = self.t2s_model.model
            ar.infer_panel = ar.infer_panel_naive_batched
            semantic = ar.infer_panel()
            for keyword in (True, False):
                _, ge = self.vits_model.decode_encp("ref", None, None)
                self._reference_mel()
                if keyword:
                    self.vits_model.decode_encp(semantic, None, None, ge=ge)
                else:
                    self.vits_model.decode_encp(semantic, None, None, ge, 1)
                self.vits_model.cfm.inference()
                pcm = self.vocoder.forward()
            yield self.audio_postprocess(pcm)
        finally:
            self.empty_cache()


class TestStages(unittest.TestCase):
    def test_measures_disjoint_calls_and_restores(self):
        engine = Engine()
        original = list(engine.render())
        ar = engine.t2s_model.model
        before = ar.infer_panel
        clock = iter(range(0, 10_000_000, 100_000))
        syncs = []
        with capture_stages(engine, lambda: syncs.append(1), lambda: next(clock)) as samples:
            self.assertEqual(list(engine.render()), original)
        report = summarize_stages(samples, 10)
        rows = report["stage_ms"]
        self.assertEqual(rows["s2_ref_encode"], {"calls": 2, "ms": .2})
        self.assertEqual(rows["s2_target_encode"], {"calls": 2, "ms": .2})
        self.assertEqual(rows["s2_cfm"], {"calls": 2, "ms": .2})
        self.assertEqual(len(syncs), 2 * sum(v["calls"] for v in rows.values()))
        self.assertIs(ar.infer_panel, before)
        self.assertNotIn("decode_encp", vars(engine.vits_model))
        self.assertEqual(list(engine.render()), original)
        with self.assertRaises(ValueError):
            summarize_stages(samples, 0)

    def test_partial_install_restores_absent_infer_panel(self):
        engine = Engine()
        engine.vocoder = object()
        ar = engine.t2s_model.model
        with self.assertRaises(AttributeError):
            with capture_stages(engine, lambda: None):
                self.fail("invalid profiling context")
        self.assertNotIn("infer_panel", vars(ar))
        self.assertNotIn("infer_panel_naive_batched", vars(ar))
        self.assertNotIn("preprocess", vars(engine.text_preprocessor))

    def test_missing_stage_and_exception_fail_closed(self):
        engine = Engine()
        with self.assertRaisesRegex(RuntimeError, "synthetic"):
            with capture_stages(engine, lambda: None):
                raise RuntimeError("synthetic")
        self.assertNotIn("forward", vars(engine.vocoder))
        with self.assertRaises(ValueError):
            summarize_stages({"teardown": [1]}, 1)


if __name__ == "__main__":
    unittest.main()
