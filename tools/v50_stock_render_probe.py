"""Bounded stock-only v5dev GPU smoke. Does not benchmark or enable a cache."""
import argparse
from contextlib import redirect_stdout, redirect_stderr
import json
import os
from pathlib import Path
import shutil
import sys
import threading
import traceback
from unittest.mock import patch
from tempfile import TemporaryDirectory

PIN = "7074c439a2964c01abe8605eff19d818238015ad"
T4_NAMES = {"Tesla T4", "NVIDIA Tesla T4", "NVIDIA T4"}


class Probe:
    def __init__(self):
        self.report = {"status": "failed", "stage": "startup", "stock_only": True,
                       "renders_requested": 1, "benchmark": False}

    def step(self, stage, fn):
        self.report["stage"] = stage
        result = fn()
        self.report["last_passed_stage"] = stage
        return result


def fail_enum(error):
    msg = str(error)
    if type(error).__name__ == "OutOfMemoryError" or msg.startswith("CUDA out of memory"):
        return "cuda_out_of_memory"
    if msg.startswith("Not the pinned stock checkpoint:"):
        return "checkpoint_mismatch"
    if isinstance(error, ImportError):
        return "import_error"
    if isinstance(error, FileNotFoundError):
        return "file_not_found"
    if isinstance(error, LookupError):
        return "lookup_error"
    if isinstance(error, ValueError):
        if msg == "Stock repeat changed native PCM":
            return "stock_repeat_unstable"
        if msg == "Profiler changed native PCM":
            return "profile_pcm_mismatch"
        if msg.startswith("Unexpected stage call count: "):
            return "stage_count_mismatch"
        if msg == "CFG projection input audit mismatch":
            return "cfg_projection_input_mismatch"
        if msg == "CFG candidate changed native PCM":
            return "cfg_pcm_mismatch"
        if msg == "CFG candidate RNG or chunk count mismatch":
            return "cfg_rng_or_chunk_mismatch"
        if msg == "CFG hit counts did not cover every chunk":
            return "cfg_hits_incomplete"
    if isinstance(error, (ValueError, AssertionError)):
        return "validation_error"
    if msg.startswith("CUDA error:"):
        return "cuda_runtime_error"
    return "runtime_error"


def render_with_primary_failure(factory, probe, receipt_path=None,
                                expected_module="GPT_SoVITS.TTS_infer_pack.TTS"):
    """Preserve only the original category before TTS.run enters recovery."""
    owner = threading.get_ident()
    original = traceback.print_exc

    def capture(*args, **kwargs):
        caller = sys._getframe(1)
        error = sys.exc_info()[1]
        if (threading.get_ident() == owner and error is not None
                and caller.f_globals.get("__name__") == expected_module
                and caller.f_code.co_name == "run"
                and "failure_kind" not in probe.report):
            probe.report["failure_kind"] = fail_enum(error)
            if receipt_path is not None:
                destination = receipt_path.with_suffix(receipt_path.suffix + ".tmp")
                try:
                    destination.write_text(json.dumps(probe.report, allow_nan=False) + "\n")
                    os.replace(destination, receipt_path)
                except OSError:
                    pass  # Keep the original in memory if the sidecar cannot be written.
        return original(*args, **kwargs)

    with patch.object(traceback, "print_exc", capture):
        return list(factory())


def hardware(torch):
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_name(0) not in T4_NAMES:
        raise ValueError("Expected one visible T4")


def inspect_output(np, out):
    if len(out) != 1 or out[0][0] != 48000:
        raise ValueError("Expected one native 48 kHz segment")
    pcm = np.asarray(out[0][1])
    if pcm.ndim != 1 or pcm.dtype != np.int16 or not np.any(pcm):
        raise ValueError("Invalid native PCM")
    return int(pcm.size)


def load_stock_config(config_type, source, destination):
    # Native TTS_Config accepts str or dict, not a pathlib.Path.
    copied = shutil.copyfile(source, destination)
    cfg = config_type(os.fspath(copied))
    if str(cfg.device).split(":")[0] != "cuda" or cfg.is_half or cfg.version != "v5dev":
        raise ValueError("Expected stock FP32 configuration")
    return cfg


def run(probe, root, ref, prompt, text, receipt_path=None, medium=None, cfg_medium=None, mask_medium=None):
    from subprocess import check_output
    if check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip() != PIN:
        raise ValueError("Expected exact pinned runtime checkout")
    os.chdir(root)
    sys.path[:0] = [str(root), str(root / "GPT_SoVITS")]

    def verify_stock():
        from tools.run_stock_v5dev_exact import CONFIG, verify
        verify(root)
        return CONFIG

    config_file = probe.step("checkpoint_integrity", verify_stock)

    def load_imports():
        import numpy as np
        import torch
        from GPT_SoVITS.TTS_infer_pack.TTS import TTS, TTS_Config
        return np, torch, TTS, TTS_Config

    np, torch, TTS, TTS_Config = probe.step("runtime_import", load_imports)
    probe.step("single_visible_t4", lambda: hardware(torch))
    with TemporaryDirectory(prefix="stock-v5dev-smoke-") as folder:
        cfg = probe.step("config", lambda: load_stock_config(
            TTS_Config, root / config_file, Path(folder) / "tts.yaml"))

        def load_engine():
            obj = TTS(cfg)
            if obj.configs.version != "v5dev" or obj.precision != torch.float32:
                raise ValueError("Expected loaded stock FP32 engine")
            return obj

        engine = probe.step("model_load", load_engine)
        with torch.no_grad():
            probe.step("reference_audio", lambda: engine.set_ref_audio(str(ref)))

        def render(seed=2027, target=text):
            return engine.run(dict(
                ref_audio_path=str(ref), prompt_text=prompt, prompt_lang="all_ko",
                text=target, text_lang="all_ko", seed=seed,
                batch_size=1, parallel_infer=False, use_cuda_graph=False,
                use_flash_attention=False, sample_steps=32, cfg_rate=1.30,
                text_split_method="cut0", split_bucket=False, return_fragment=False,
                streaming_mode=False, cache_dit_mode="off",
            ))

        if mask_medium is not None:
            from v50_mask_pcm import TORCH, native
            compare = probe.step("mask_compare", lambda: native(
                probe, engine, torch, np, render, render_with_primary_failure,
                root, text, mask_medium))
            probe.report.update(status="completed", stage="finished", results=compare,
                                torch_build=TORCH, cuda="13.0")
            return

        if cfg_medium is not None:
            from time import perf_counter
            from v50_cfg_step_reuse_lab import reuse_t4_step
            from v50_cfg_parity_protocol import benchmark_cfg, Sample

            cases = {"short": text, "medium": cfg_medium}
            device = torch.device(engine.configs.device)
            cfm = engine.vits_model.cfm
            if (cfm.training or cfm.use_step_embedding or not cfm.use_static_cache
                    or cfm.cfg_drop_text or cfm.noise_temperature != 0.875):
                raise ValueError("Unexpected stock v5dev CFG configuration")
            original = cfm.inference

            def invoke(label, seed, mode):
                chunks = 0

                def counted(*args, **kwargs):
                    nonlocal chunks
                    if len(args) != 4 or args[3] != 32 or kwargs.get("inference_cfg_rate") != 1.30:
                        raise ValueError("Unexpected CFG step settings")
                    chunks += 1
                    return original(*args, **kwargs)

                def native():
                    out = render_with_primary_failure(lambda: render(seed, cases[label]), probe)
                    if "failure_kind" in probe.report:
                        raise RuntimeError("Original stock render threw before recovery")
                    return out

                torch.cuda.synchronize(device)
                start = perf_counter()
                stats = None
                with patch.object(cfm, "inference", counted):
                    if mode == "stock":
                        out = native()
                    else:
                        with reuse_t4_step(cfm.estimator, audit=(mode == "audit")) as stats:
                            out = native()
                torch.cuda.synchronize(device)
                elapsed = perf_counter() - start
                inspect_output(np, out)
                return Sample(np.asarray(out[0][1]).tobytes(order="C"),
                              torch.random.get_rng_state().numpy().tobytes(),
                              torch.cuda.get_rng_state(device).numpy().tobytes(), elapsed, chunks,
                              stats.hits if stats else 0, stats.matched_steps if stats else 0,
                              stats.misses if stats else 0)

            compare = probe.step("cfg_compare", lambda: benchmark_cfg(invoke))
            probe.report.update(status="completed", stage="finished", results=compare)
            return

        if medium is not None:
            import importlib
            from v50_stock_stage_probe import trace_stock
            from v50_stock_stage_protocol import profile_cases
            module = importlib.import_module(TTS.__module__)
            device = torch.device(engine.configs.device)
            cases = {"short": text, "medium": medium}

            def invoke(label, seed, profiled):
                def native():
                    out = render_with_primary_failure(lambda: render(seed, cases[label]), probe)
                    if "failure_kind" in probe.report:
                        raise RuntimeError("Original stock render threw before recovery")
                    return out
                if profiled:
                    out, metrics = trace_stock(engine, module, native, cuda=torch.cuda, device=device)
                else:
                    out, metrics = native(), None
                inspect_output(np, out)
                return np.asarray(out[0][1]).tobytes(order="C"), metrics

            profiles = probe.step("stage_profile", lambda: profile_cases(
                invoke, sync=lambda: torch.cuda.synchronize(device)))
            probe.report.update(status="completed", stage="finished", stage_profiles=profiles)
            return

        out = probe.step("single_stock_render", lambda: render_with_primary_failure(render, probe, receipt_path))
        if "failure_kind" in probe.report:
            raise RuntimeError("Original stock render threw before recovery")
        samples = probe.step("native_pcm_validation", lambda: inspect_output(np, out))
        probe.report.update(status="completed", stage="finished", native_sample_count=samples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--ref", required=True, type=Path)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--text", required=True)
    parser.add_argument("--failure-receipt", type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--stage-medium", help="Opt-in second fixed target for stock stage profiling")
    modes.add_argument("--cfg-medium", help="Opt-in middle length for the CFG A/B experiment")
    modes.add_argument("--mask-medium", help="Enable compact mask native PCM A/B")
    args = parser.parse_args()
    probe = Probe()
    if args.stage_medium is not None:
        probe.report = {"status": "failed", "stage": "startup", "stock_only": True, "profile_only": True}
    if args.mask_medium is not None:
        probe.report = {"status": "failed", "stage": "startup", "mask_only": True}
    if args.cfg_medium is not None:
        probe.report = {"status": "failed", "stage": "startup", "cfg_only": True}
    try:
        root = args.root.resolve(strict=True)
        ref = args.ref.resolve(strict=True)
        if not args.prompt.strip() or not args.text.strip() or any(x is not None and not x.strip() for x in (args.stage_medium,args.cfg_medium,args.mask_medium)):
            raise ValueError("Expected nonempty reference and target texts")
        for key in list(os.environ):
            if key.startswith("GSV_DBCACHE"):
                del os.environ[key]
        os.environ.update(GSV_DBCACHE="off", GSV_EXACT_REF_MEL_CACHE="0")
        # Only emit gate names, allowlisted failure kinds, and a sample count.
        with open(os.devnull, "w") as sink, redirect_stdout(sink), redirect_stderr(sink):
            run(probe, root, ref, args.prompt, args.text, args.failure_receipt, args.stage_medium, args.cfg_medium, args.mask_medium)
    except Exception as exc:
        probe.report.setdefault("failure_kind", fail_enum(exc))
    print(json.dumps(probe.report, allow_nan=False))
    return 0 if probe.report["status"] == "completed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
