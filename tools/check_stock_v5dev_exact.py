"""Verify exact PCM and measure warm stock v5dev reuse on the current CUDA host."""
import argparse
import json
import os
from pathlib import Path
import shutil
import statistics
import sys
import tempfile
import time

from run_stock_v5dev_exact import CONFIG, ROOT, verify


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ref", required=True, type=Path)
    parser.add_argument("--prompt", required=True, help="Text spoken in --ref")
    parser.add_argument("--text", required=True, help="Korean target line")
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

        def render(seed, enabled):
            os.environ["GSV_EXACT_REF_MEL_CACHE"] = "1" if enabled else "0"
            torch.cuda.synchronize()
            start = time.perf_counter()
            out = list(engine.run(dict(ref_audio_path=str(path), prompt_text=args.prompt,
                prompt_lang="all_ko", text=args.text, text_lang="all_ko", seed=seed,
                batch_size=1, parallel_infer=False, use_cuda_graph=False, use_flash_attention=False,
                sample_steps=32, cfg_rate=1.30, text_split_method="cut0", split_bucket=False,
                return_fragment=False, streaming_mode=False, cache_dit_mode="off")))
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            if len(out) != 1 or out[0][0] != 48000:
                raise ValueError("Expected single native 48 kHz output")
            pcm = np.asarray(out[0][1])
            if pcm.ndim != 1 or pcm.dtype != np.int16 or not np.any(pcm):
                raise ValueError("Invalid native PCM")
            return pcm, elapsed

        render(1889, False)
        render(1889, True)
        report = {False: [], True: []}
        for i, seed in enumerate((2027, 5003, 8699, 13997, 18313, 22531)):
            output = {}
            for mode in ((False, True) if i % 2 == 0 else (True, False)):
                output[mode], elapsed = render(seed, mode)
                report[mode].append(elapsed)
            if not np.array_equal(output[False], output[True]):
                parser.exit(2, "Native PCM changed at fixed seed; leave optimization disabled.\n")
        if getattr(engine, "_exact_ref_mel", None) is None or engine._exact_ref_mel.hits < 6:
            parser.exit(2, "Reference cache did not hit six times; no acceleration validated.\n")
        print(json.dumps(dict(identical_pcm_pairs=6,
              baseline_median_seconds=statistics.median(report[False]),
              optimized_median_seconds=statistics.median(report[True]))))


if __name__ == "__main__":
    main()
