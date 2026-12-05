"""Verify exact PCM and measure warm stock v5dev reuse on the current CUDA host."""
import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time

if __package__:
    from .run_stock_v5dev_exact import CONFIG, ROOT, verify
    from .stock_v5dev_exact_protocol import InvalidBenchmark, Render, benchmark
else:
    from run_stock_v5dev_exact import CONFIG, ROOT, verify
    from stock_v5dev_exact_protocol import InvalidBenchmark, Render, benchmark


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ref", required=True, type=Path)
    parser.add_argument("--prompt", required=True, help="Text spoken in --ref")
    parser.add_argument("--text", required=True, help="Korean target line")
    parser.add_argument("--profile-stages", action="store_true",
                        help="Separate synchronized stock diagnostic; not throughput")
    args = parser.parse_args()
    path = args.ref.resolve(strict=True)
    if not args.prompt.strip() or not args.text.strip():
        parser.error("prompt and text must not be blank")
    os.chdir(ROOT)
    sys.path[:0] = [str(ROOT), str(ROOT / "GPT_SoVITS")]
    verify(ROOT)
    for key in list(os.environ):
        if key.startswith("GSV_DBCACHE"):
            del os.environ[key]
    os.environ["GSV_DBCACHE"] = "off"
    import numpy as np
    import torch
    if not torch.cuda.is_available():
        parser.error("CUDA device required for the full benchmark")
    from GPT_SoVITS.TTS_infer_pack.TTS import TTS, TTS_Config

    with tempfile.TemporaryDirectory(prefix="verify-v5dev-") as folder:
        cfg = shutil.copyfile(ROOT / CONFIG, Path(folder) / "tts.yaml")
        engine = TTS(TTS_Config(cfg))

        device = torch.device(engine.configs.device)
        if device.type != "cuda":
            parser.error("The engine must actually use CUDA")

        def hits():
            return getattr(getattr(engine, "_exact_ref_mel", None), "hits", 0)

        def render(seed, enabled):
            os.environ["GSV_EXACT_REF_MEL_CACHE"] = "1" if enabled else "0"
            before = hits()
            torch.cuda.synchronize(device)
            start = time.perf_counter()
            out = list(engine.run(dict(ref_audio_path=str(path), prompt_text=args.prompt,
                prompt_lang="all_ko", text=args.text, text_lang="all_ko", seed=seed,
                batch_size=1, parallel_infer=False, use_cuda_graph=False, use_flash_attention=False,
                sample_steps=32, cfg_rate=1.30, text_split_method="cut0", split_bucket=False,
                return_fragment=False, streaming_mode=False, cache_dit_mode="off")))
            torch.cuda.synchronize(device)
            elapsed = time.perf_counter() - start
            if len(out) != 1 or out[0][0] != 48000:
                raise ValueError("Expected single native 48 kHz output")
            pcm = np.asarray(out[0][1])
            if pcm.ndim != 1 or pcm.dtype != np.int16 or not np.any(pcm):
                raise ValueError("Invalid native PCM")
            # Snapshot native bytes outside the measured interval: no shared
            # output buffer can mask a parity failure in a later request.
            after = hits()
            if after < before:
                raise InvalidBenchmark("Reference cache was reset during a warm run.")
            return Render(pcm.tobytes(order="C"), elapsed, after - before)

        try:
            if args.profile_stages:
                if __package__:
                    from .stock_v5dev_stages import capture_stages, summarize_stages
                else:
                    from stock_v5dev_stages import capture_stages, summarize_stages

                # Prime stock caches and library state before collecting profiles.
                render(47, False)
                rows = []
                for index, seed in enumerate((47, 312, 2026)):
                    def profiled():
                        with capture_stages(engine, lambda: torch.cuda.synchronize(device)) as stages:
                            sample = render(seed, False)
                        return sample, summarize_stages(stages, sample.seconds * 1e3)

                    if index % 2:
                        measured, row = profiled()
                        control = render(seed, False)
                    else:
                        control = render(seed, False)
                        measured, row = profiled()
                    if measured.hits or control.hits:
                        raise ValueError("Stock stage profiling unexpectedly hit the added cache")
                    if measured.pcm != control.pcm:
                        raise ValueError("Stage profiling changed PCM; measurements rejected")
                    row.update(seed=seed, control_wall_ms=control.seconds * 1e3)
                    rows.append(row)
                report = {"mode": "stock_synchronized_attribution", "pcm_equal": True,
                          "profile": rows}
            else:
                report = benchmark(render)
        except (InvalidBenchmark, ValueError) as error:
            parser.exit(2, str(error) + "\n")
        report["cuda_device"] = torch.cuda.get_device_name(device)
        report["torch_version"] = str(torch.__version__)
        print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
