"""Native CPU regression for the unintegrated reference memo prototype."""
import argparse
import json
import statistics
import time
from pathlib import Path

import torch

from bench_stock_v5dev_reference_encoder_cpu import make_native_reference, equal_fp32_bits, check
from stock_v5dev_ref_memo_cpu import CPUReferenceMemo


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    args = p.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(523907)
    model = make_native_reference(args.root.resolve())
    model.quantizer.vq.layers[0]._codebook.embed.normal_(0, .1)
    codes = torch.randint(1024, (1, 1, 75))
    phones = torch.randint(60, (1, 18))
    ref = torch.randn(1, 1025, 150)
    memo = CPUReferenceMemo()
    cases, ms = {}, []

    def run(case, expected_hit, active=model, current=ref, compare=True):
        before = memo.hits
        start = time.perf_counter_ns()
        result = memo.get(active, codes, phones, current)
        elapsed = (time.perf_counter_ns() - start)/1e6
        check(memo.hits - before == int(expected_hit), case + " hit policy")
        if compare:
            actual = active.decode_encp(codes, phones, current)
            check(all(equal_fp32_bits(x,y) for x,y in zip(result,actual)), case + " parity")
        if case == "stable repeat":
            ms.append(elapsed)
        cases[case] = "hit" if expected_hit else "miss"
        return result

    with torch.no_grad():
        run("cold", False)
        for _ in range(12):
            run("stable repeat", True)
        pair = run("defensive output clone", True)
        for t in pair:
            t.zero_()
        run("after output contamination", True)
        edited = ref.clone()
        run("equal bytes, different reference tensor", False, current=edited)
        edited.mul_(.92)
        run("in-place reference edit", False, current=edited)
        run("back to original reference", False)
        codes.add_(1)
        run("in-place code edit", False)
        phones.add_(1)
        run("in-place phone edit", False)
        model.quantizer.vq.layers[0]._codebook.embed.mul_(.923)
        run("in-place codebook edit", False)
        next(model.ref_enc.parameters()).mul_(1.07)
        run("in-place weight update", False)
        run("stable after mutation", True)
        model.ref_enc.train()
        run("child dropout training", False, compare=False)
        model.ref_enc.eval()
        run("eval after training bypass", False)
        with torch.autocast("cpu"):
            run("autocast bypass", False, compare=False)
        run("restore FP32 after autocast", False)
        with torch.inference_mode():
            frozen = ref.clone()
        run("unversioned inference tensor", False, current=frozen)
        run("no reuse after unversioned tensor", False)
        other = make_native_reference(args.root.resolve())
        other.quantizer.vq.layers[0]._codebook.embed.normal_(0, .1)
        run("new model", False, active=other)
        run("new model warm", True, active=other)
        memo.clear()
        run("explicit invalidation", False, active=other)
    print(json.dumps({"torch":torch.__version__, "cases":cases,
                      "warm_hit_median_ms": statistics.median(ms),
                      "warm_exact_pairs": len(ms)}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
