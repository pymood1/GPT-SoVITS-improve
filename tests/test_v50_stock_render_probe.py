import unittest
from contextlib import redirect_stderr
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import traceback
import numpy as np
from tools.v50_stock_render_probe import Probe, fail_enum, hardware, inspect_output, load_stock_config, render_with_primary_failure


class FakeTorch:
    class cuda:
        @staticmethod
        def get_device_name(index):
            return "Tesla T4"
        @staticmethod
        def device_count():
            return 1


class ProbeTests(unittest.TestCase):
    def test_failed_gate_keeps_last_success(self):
        p = Probe()
        self.assertEqual(p.step("checkpoint_integrity", lambda: 1), 1)

        def fail():
            raise FileNotFoundError("/sensitive/reference.wav")
        with self.assertRaises(FileNotFoundError):
            p.step("runtime_import", fail)
        self.assertEqual(p.report["stage"], "runtime_import")
        self.assertEqual(p.report["last_passed_stage"], "checkpoint_integrity")
        self.assertTrue(p.report["stock_only"])
        self.assertFalse(p.report["benchmark"])

    def test_reports_primary_before_recovery_fails(self):
        p = Probe()
        p.step("reference_audio", lambda: None)
        p.report["stage"] = "single_stock_render"
        with TemporaryDirectory() as directory:
            path = Path(directory) / "receipt.json"

            def run():
                try:
                    raise ModuleNotFoundError("/private/synthesis")
                except ModuleNotFoundError:
                    traceback.print_exc()
                    self.assertEqual(json.loads(path.read_text())["failure_kind"], "import_error")
                    yield 16000, np.zeros(8, dtype=np.int16)
                    raise FileNotFoundError("/private/reload")

            original = traceback.print_exc
            with redirect_stderr(io.StringIO()), self.assertRaises(FileNotFoundError):
                render_with_primary_failure(run, p, path, expected_module=__name__)
            self.assertIs(traceback.print_exc, original)
            stored = json.loads(path.read_text())
            self.assertEqual(stored["last_passed_stage"], "reference_audio")
            self.assertEqual(stored["failure_kind"], "import_error")
            self.assertNotIn("/private", path.read_text())

    def test_valid_render_does_not_create_failure_receipt(self):
        p = Probe()
        with TemporaryDirectory() as directory:
            path = Path(directory) / "receipt.json"
            output = render_with_primary_failure(
                lambda: iter([(48000, np.ones(3, dtype=np.int16))]), p, path)
            self.assertEqual(inspect_output(np, output), 3)
            self.assertFalse(path.exists())

    def test_strict_pcm_gate(self):
        good = (48000, np.array([0, -2, 4], dtype=np.int16))
        self.assertEqual(inspect_output(np, [good]), 3)
        for out in ([], [good, good], [(32000, good[1])],
                    [(48000, np.zeros(8, dtype=np.int16))],
                    [(48000, good[1].astype(np.float32))]):
            with self.subTest(out=out), self.assertRaises(ValueError):
                inspect_output(np, out)

    def test_config_constructor_gets_string_and_unchanged_yaml(self):
        from types import SimpleNamespace

        with TemporaryDirectory() as directory:
            src = Path(directory) / "stock.yaml"
            src.write_bytes(b"custom:\n  version: v5dev\n  device: cuda\n  is_half: false\n")
            dst = Path(directory) / "scratch.yaml"

            def constructor(path):
                self.assertIsInstance(path, str)
                self.assertEqual(Path(path), dst)
                self.assertEqual(Path(path).read_bytes(), src.read_bytes())
                return SimpleNamespace(device="cuda", is_half=False, version="v5dev")

            self.assertEqual(load_stock_config(constructor, src, dst).version, "v5dev")
            for device, half, version in (("cpu", False, "v5dev"),
                                           ("cuda", True, "v5dev"),
                                           ("cuda", False, "v5turbo")):
                with self.subTest(device=device, half=half, version=version), self.assertRaises(ValueError):
                    load_stock_config(lambda _: SimpleNamespace(
                        device=device, is_half=half, version=version), src, dst)

    def test_hardware_and_allowlist(self):
        hardware(FakeTorch)
        for exc, label in ((ImportError("secret name"),"import_error"),
                           (ValueError("secret"),"validation_error"),
                           (RuntimeError("CUDA out of memory at secret path"),"cuda_out_of_memory"),
                           (ValueError("Not the pinned stock checkpoint: /secret"),"checkpoint_mismatch")):
            self.assertEqual(fail_enum(exc),label)


if __name__ == "__main__":
    unittest.main()
