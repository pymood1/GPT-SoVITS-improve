import unittest
import numpy as np
from tools.v50_stock_render_probe import Probe, fail_enum, hardware, inspect_output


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

    def test_strict_pcm_gate(self):
        good = (48000, np.array([0, -2, 4], dtype=np.int16))
        self.assertEqual(inspect_output(np, [good]), 3)
        for out in ([], [good, good], [(32000, good[1])],
                    [(48000, np.zeros(8, dtype=np.int16))],
                    [(48000, good[1].astype(np.float32))]):
            with self.subTest(out=out), self.assertRaises(ValueError):
                inspect_output(np, out)

    def test_hardware_and_allowlist(self):
        hardware(FakeTorch)
        for exc, label in ((ImportError("secret name"),"import_error"),
                           (ValueError("secret"),"validation_error"),
                           (RuntimeError("CUDA out of memory at secret path"),"cuda_out_of_memory"),
                           (ValueError("Not the pinned stock checkpoint: /secret"),"checkpoint_mismatch")):
            self.assertEqual(fail_enum(exc),label)


if __name__ == "__main__":
    unittest.main()
