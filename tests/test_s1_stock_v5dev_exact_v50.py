"""CPU-only checks of the V50 submission contract, never launch a GPU."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import wave

from tools import kaggle_s1_stock_v5dev_exact_v50 as pilot


class StockPilotTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.mount = Path(tmp.name)
        self.kernel = self.mount/pilot.SOURCE_SLUG
        self.root = self.kernel/"expanded-alignment/ko_guard"
        self.root.mkdir(parents=True)
        self.path = self.root/"fixture.wav"
        with wave.open(str(self.path), "wb") as wav:
            wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            wav.writeframes(b"\x01\x00"*48000)
        self.source = dict(code_sha=pilot.SOURCE_SHA, status="completed",
                           actual_cases=432, workers={"a": 0})
        item = dict(path=self.path.name, text="fixture",
                    pcm_sha256=hashlib.sha256(self.path.read_bytes()).hexdigest())
        self.manifest = dict(dataset="kresnik/zeroth_korean", license="CC-BY-4.0",
                             split="test", sample_rate=16000, verified_same_speaker=True,
                             revision="a"*40, pairs=[{"reference": item}, {"reference": item}])

    def write(self):
        (self.kernel/"s1-next-result.json").write_text(json.dumps(self.source))
        (self.root/"manifest.json").write_text(json.dumps(self.manifest))

    def test_pinned_reference(self):
        self.write()
        self.assertEqual(pilot.source_reference(self.mount), (self.path, "fixture", "a"*40))

    def test_wrong_source_revision_stop(self):
        self.source["code_sha"] = "b"*40
        self.write()
        with self.assertRaises(ValueError):
            pilot.source_reference(self.mount)

    def test_modified_wav_stop(self):
        self.write()
        with self.path.open("ab") as f:
            f.write(b"bad")
        with self.assertRaises(ValueError):
            pilot.source_reference(self.mount)

    def test_path_escape_stop(self):
        item = self.manifest["pairs"][0]["reference"]
        (self.root.parent/"fixture.wav").write_bytes(self.path.read_bytes())
        item["path"] = "../fixture.wav"
        self.write()
        with self.assertRaises(ValueError):
            pilot.source_reference(self.mount)

    def test_request_must_be_pinned_single_corpus(self):
        req = dict(code_sha="b"*40, profile=pilot.PROFILE, source_kernel=pilot.SOURCE_KERNEL)
        pilot.validate_request(req)
        with self.assertRaises(ValueError):
            pilot.validate_request(dict(req, source_kernel="other"))

    def test_notebook_bootstraps_absent_scratch(self):
        work = self.mount / "kaggle" / "tmp"
        output = self.mount / "result.json"
        req = dict(code_sha="b"*40, profile=pilot.PROFILE, source_kernel=pilot.SOURCE_KERNEL)

        def check_run(request, report, private):
            self.assertEqual(request, req)
            self.assertEqual(report["stage"], "scratch")
            self.assertTrue(private.is_dir())
            self.assertEqual(private.parent, work)
            self.assertNotEqual(private.parent, output.parent)
            report.update(status="completed", stage="fixture")

        self.assertFalse(work.exists())
        with patch.object(pilot, "RESULT", output), patch.object(pilot, "WORK_ROOT", work), \
                patch.object(pilot, "run", side_effect=check_run) as called:
            pilot.main(req)
        called.assert_called_once()
        self.assertEqual(json.loads(output.read_text())["status"], "completed")
        self.assertEqual(list(work.iterdir()), [])

    def test_setup_targets_actual_checkout(self):
        root = self.mount / "tmp" / "unique" / "runtime"
        work = self.mount / "tmp"
        with patch.object(pilot, "WORK_ROOT", work):
            result = pilot.relocate_setup(b'a="/content/GPT-SoVITS"\nb="/content/huggingface"\n', root)
        self.assertIn(str(root).encode(), result)
        self.assertIn(str(work / "huggingface").encode(), result)

    def test_homogeneous_host_only_exposes_one_t4(self):
        first = "GPU-01234567-89ab-cdef-0123-456789abcdef"
        second = "GPU-81234567-89ab-cdef-0123-456789abcdef"
        report = {}
        self.assertEqual(pilot.select_one_t4(f"Tesla T4, {first}", report), first)
        self.assertEqual(report, {"host_gpu_count": 1, "host_t4_count": 1})
        pair = f"Tesla T4, {first}\nNVIDIA T4, {second}\n"
        self.assertEqual(pilot.select_one_t4(pair, report), first)
        self.assertEqual(report, {"host_gpu_count": 2, "host_t4_count": 2})
        self.assertNotIn(first, str(report))
        for fixture in ("", pair.replace("NVIDIA T4", "NVIDIA P100"),
                        pair.replace(second, first), pair.replace(second, "invalid"),
                        pair + f"NVIDIA T4, {second}\n"):
            with self.subTest(fixture=fixture), self.assertRaises(ValueError):
                pilot.select_one_t4(fixture, {})

    def test_benchmark_entry_converts_path_only_in_external_copy(self):
        root = self.mount / "runtime"
        (root / "tools").mkdir(parents=True)
        source = root / "tools/check_stock_v5dev_exact.py"
        private = self.mount / "private"
        private.mkdir()
        line = b"        engine = TTS(TTS_Config(cfg))\n"
        raw = b"before\n" + line + b"after\n"
        source.write_bytes(raw)
        entry = pilot.prepare_benchmark_entry(root, private)
        self.assertEqual(entry.parent, private)
        self.assertEqual(entry.read_bytes(), raw.replace(b"TTS_Config(cfg)", b"TTS_Config(os.fspath(cfg))"))
        self.assertEqual(source.read_bytes(), raw)
        for invalid in (b"", line + line):
            source.write_bytes(invalid)
            with self.assertRaises(ValueError):
                pilot.prepare_benchmark_entry(root, private)

    def test_benchmark_failure_safe_taxonomy(self):
        logfile = self.mount / "benchmark.log"
        self.assertEqual(pilot.classify_benchmark_failure(logfile), "benchmark_log_missing")
        for detail, label in (
            ("ValueError: Not the pinned stock checkpoint: /private/name", "checkpoint_mismatch"),
            ("check_stock.py: error: CUDA device required for the full benchmark", "cuda_unavailable"),
            ("torch.OutOfMemoryError: CUDA out of memory. /private/speech", "cuda_out_of_memory"),
            ("FileNotFoundError: /private/speech", "file_not_found"),
            ("Stock repeated PCM differs before timing; parity is inconclusive.", "stock_repeat_unstable"),
            ("RuntimeError: unknown phrase: private data", "runtime_error"),
        ):
            with self.subTest(label=label):
                logfile.write_text("noise\n" * 10000 + detail + "\n")
                self.assertEqual(pilot.classify_benchmark_failure(logfile), label)
                self.assertNotIn("private", pilot.classify_benchmark_failure(logfile))

    def test_stock_only_receipt_and_profile(self):
        pilot.validate_request(dict(code_sha="b"*40, profile=pilot.PROBE_PROFILE,
                                    source_kernel=pilot.SOURCE_KERNEL))
        common = dict(stock_only=True, benchmark=False, renders_requested=1)
        good = dict(common, status="completed", stage="finished",
                    last_passed_stage="native_pcm_validation", native_sample_count=4800)
        failed = dict(common, status="failed", stage="model_load",
                      last_passed_stage="config", failure_kind="file_not_found")
        self.assertEqual(pilot.validate_probe_receipt(good), good)
        self.assertEqual(pilot.validate_probe_receipt(failed), failed)
        for bad in (dict(good, native_sample_count=-1), dict(good, waveform="private"),
                    dict(good, renders_requested=2), dict(failed, failure_kind="private path"),
                    dict(good, benchmark=True), dict(failed, stage="finished")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                pilot.validate_probe_receipt(bad)

    def test_numeric_result_only(self):
        good = dict(identical_pcm_pairs=6, warmed_requests_with_hits=6,
                    minimum_optimized_hits=1, baseline_repeat_control=True, baseline_median_seconds=1.,
                    optimized_median_seconds=1.01, paired_median_savings_ms=-10.,
                    pairs_faster=1, cuda_device="Tesla T4", torch_version="2.10.0+cu128")
        self.assertEqual(pilot.validate_metrics(good), good)
        for extra in (dict(prompt="must not export"), dict(cuda_device="5060 Ti"),
                      dict(identical_pcm_pairs=5), dict(baseline_median_seconds=float("nan"))):
            with self.assertRaises(ValueError):
                pilot.validate_metrics(dict(good, **extra))


if __name__ == "__main__":
    unittest.main()
