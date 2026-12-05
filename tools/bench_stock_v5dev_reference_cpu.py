"""CPU-only timing of the stock v5dev reference-mel stage, not TTS latency."""
import argparse
import ast
import json
import os
from pathlib import Path
import statistics
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
CASES = ((16000, 1), (32000, 1), (48000, 2))
DURATIONS = (3, 6, 10)


def load_native_reference():
    import torch
    import torchaudio

    from GPT_SoVITS.module.exact_ref_mel_cache import ExactRefMelCache, exact_context
    from GPT_SoVITS.module.mel_processing import mel_spectrogram_torch

    # Use the pinned checkout's exact function bodies without importing models.
    module = ast.parse((ROOT / "GPT_SoVITS/TTS_infer_pack/TTS.py").read_text(encoding="utf-8"))
    tts = next(n for n in module.body if isinstance(n, ast.ClassDef) and n.name == "TTS")
    method = next(n for n in tts.body if isinstance(n, ast.FunctionDef) and n.name == "_reference_mel")
    consts = {"spec_min","spec_max","resample_transform_dict","mel_fn","mel_fn_v4"}
    functions = {"resample","norm_spec"}

    def wanted(n):
        return (isinstance(n, ast.FunctionDef) and n.name in functions
                or isinstance(n, ast.Assign) and len(n.targets) == 1
                and isinstance(n.targets[0], ast.Name) and n.targets[0].id in consts)

    ctx = dict(torch=torch,torchaudio=torchaudio,ExactRefMelCache=ExactRefMelCache,
               exact_context=exact_context,mel_spectrogram_torch=mel_spectrogram_torch,os=os)
    isolated = ast.Module(body=[n for n in module.body if wanted(n)]+[method], type_ignores=[])
    exec(compile(isolated, "<native reference frontend>", "exec"), ctx)
    return ctx["_reference_mel"]


def measure_case(torch, preprocess, sr, channels, length, samples):
    rng = torch.Generator().manual_seed(1723)
    raw = torch.rand((channels, sr*length), generator=rng) * .4 - .2
    e = SimpleNamespace(precision=torch.float32, configs=SimpleNamespace(device="cpu", version="v5dev"),
                        prompt_cache=dict(raw_audio=raw, raw_sr=sr), _exact_ref_mel=None)
    durations = {k: [] for k in ("baseline", "warm_hit", "new_entry")}
    with torch.no_grad(), patch.dict(os.environ):
        os.environ["GSV_EXACT_REF_MEL_CACHE"]="0"
        baseline = preprocess(e).clone()
        os.environ["GSV_EXACT_REF_MEL_CACHE"]="1"
        preprocess(e)
        warm = e._exact_ref_mel
        if warm is None:
            raise ValueError("No cache was constructed in the CPU reference path")

        orders = (("baseline", "warm_hit", "new_entry"), ("new_entry", "warm_hit", "baseline"),
                  ("warm_hit", "baseline", "new_entry"), ("new_entry", "baseline", "warm_hit"))
        for trial in range(samples):
            for mode in orders[trial % len(orders)]:
                os.environ["GSV_EXACT_REF_MEL_CACHE"] = "0" if mode == "baseline" else "1"
                e._exact_ref_mel = None if mode == "new_entry" else warm
                before = warm.hits
                start = time.perf_counter_ns()
                got = preprocess(e)
                elapsed = time.perf_counter_ns() - start
                if not torch.equal(got, baseline) or elapsed <= 0:
                    raise ValueError("CPU reference tensor parity or clock failed")
                if warm.hits - before != int(mode == "warm_hit"):
                    raise ValueError("Cache hit observation disagreed with timed mode")
                durations[mode].append(elapsed / 1.e6)
    return dict(sample_rate=sr, channels=channels, seconds=length, samples=samples,
                identical_tensors=3*samples,
                median_ms={k: round(statistics.median(v), 6) for k, v in durations.items()},
                median_warm_savings_ms=round(statistics.median(
                    b-w for b,w in zip(durations["baseline"], durations["warm_hit"])),6),
                median_new_entry_overhead_ms=round(statistics.median(
                    c-b for c,b in zip(durations["new_entry"], durations["baseline"])),6))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples",type=int,default=32)
    parser.add_argument("--threads",type=int,choices=(1,2,4),default=2)
    args=parser.parse_args()
    if not 8 <= args.samples <= 128 or args.samples % 4:
        parser.error("samples must be a multiple of four from 8 to 128")
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    import torch
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    function=load_native_reference()
    cases=[measure_case(torch,function,rate,channels,length,args.samples)
           for rate,channels in CASES for length in DURATIONS]
    print(json.dumps(dict(scope="cpu_reference_mel_only",threads=args.threads,
                          torch_version=str(torch.__version__),cases=cases),allow_nan=False))


if __name__=="__main__":
    main()
