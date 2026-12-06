"""CPU diagnostic: admit a native reference only when two native runs agree."""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median
from time import perf_counter
from types import SimpleNamespace

import torch

from bench_stock_v5dev_reference_encoder_cpu import equal_fp32_bits
from check_stock_v5dev_prompt_reference_cpu import native_prompt_runner
from check_stock_v5dev_trained_reference_cpu import load_reference_only


def admitted(native):
    first = native()
    snap = tuple(t.clone() for t in first)
    again = native()
    if (len(snap) != 2 or len(again) != 2
            or not all(t.dtype == u.dtype == torch.float32 and
                       t.stride() == u.stride() and torch.isfinite(t).all().item()
                       and equal_fp32_bits(t, u) for t, u in zip(snap, again))):
        return first, None
    return first, snap


def cpu_checks():
    def sample(a):
        return torch.tensor([a], dtype=torch.float32), torch.tensor([1.0])
    for pair, accept in [((1.0, 1.0), True), ((1.0, 2.0), False),
                         ((0.0, -0.0), False), ((float("nan"), float("nan")), False)]:
        iterator = iter(map(sample, pair))
        first, result = admitted(lambda: next(iterator))
        assert (result is not None) == accept
        if accept:
            first[0].zero_()
            assert result[0].item() == 1
    shared = sample(1.)
    n = 0
    def reused_storage():
        nonlocal n
        n += 1
        shared[0].fill_(n)
        return shared
    assert admitted(reused_storage)[1] is None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("tts", type=Path)
    p.add_argument("checkpoint", type=Path)
    args = p.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(7937)
    cpu_checks()
    model, _, channels = load_reference_only(args.root.resolve(), args.checkpoint)
    native = native_prompt_runner(args.tts)
    rows = []
    with torch.no_grad():
        for seconds in (3, 6, 10):
            stats = Counter()
            admit_ms, native_ms, clone_ms = [], [], []
            for _ in range(4):
                prompt = {"prompt_semantic": torch.randint(1024, (seconds*25,)),
                          "phones": torch.randint(60, (seconds*6,)).tolist(),
                          "refer_spec": [(torch.randn(1, channels, seconds*50).abs(), None)]}
                engine = SimpleNamespace(prompt_cache=prompt, configs=SimpleNamespace(device="cpu"),
                                         precision=torch.float32, vits_model=model)
                rng = torch.random.get_rng_state()
                t0 = perf_counter()
                _, candidate = admitted(lambda: native(engine))
                admit_ms.append((perf_counter()-t0)*1000)
                stats["admitted" if candidate is not None else "rejected"] += 1
                for _ in range(3):
                    t0 = perf_counter()
                    expected = native(engine)
                    native_ms.append((perf_counter()-t0)*1000)
                    if candidate is not None:
                        t0 = perf_counter()
                        hit = tuple(x.clone() for x in candidate)
                        clone_ms.append((perf_counter()-t0)*1000)
                        stats["post_admission_exact" if all(equal_fp32_bits(x, y) for x, y in zip(expected, hit))
                              else "post_admission_mismatch"] += 1
                assert torch.equal(rng, torch.random.get_rng_state())
            rows.append({"seconds_nominal": seconds, **stats,
                         "admission_ms_median": median(admit_ms), "native_ms_median": median(native_ms),
                         "clone_only_ms_median": median(clone_ms) if clone_ms else None})
    print(json.dumps({"torch": torch.__version__, "threads": torch.get_num_threads(),
                      "mkldnn": torch.backends.mkldnn.enabled, "synthetic_inputs": True,
                      "cpu_only": True, "waveform_test": False, "cases": rows}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
