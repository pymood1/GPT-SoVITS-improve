"""Run a trained-weight CPU check of native v5dev reference features only."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import statistics
import time
from types import SimpleNamespace

import torch

from bench_stock_v5dev_reference_encoder_cpu import make_native_reference, equal_fp32_bits, check
from check_stock_v5dev_prompt_reference_cpu import native_prompt_runner
from stock_v5dev_prompt_reference_cpu import CPUPromptReferenceMemo

EXPECTED = "16c11fc588a9229a479316a11fc0f518087e79773f5271666a90b39d50460407"
ROOTS = ("ref_enc","quantizer","enc_p","bridge","wns1")


def load_exact(path):
    with path.open("rb") as f:
        digest = hashlib.file_digest(f,"sha256").hexdigest()
        if digest != EXPECTED:
            raise ValueError("Official s2Gv5dev checkpoint digest mismatch")
        f.seek(0)
        prefix = f.read(2)
        if prefix == b"PK":
            f.seek(0)
            return torch.load(f, map_location="cpu", weights_only=True)
        # Native SoVITS stores its version tag over the first two ZIP bytes.
        return torch.load(io.BytesIO(b"PK"+f.read()), map_location="cpu", weights_only=True)


def load_reference_only(root, path):
    chk = load_exact(path)
    if not {"config","weight"}.issubset(chk):
        raise ValueError("Expected full v5dev weights, not an adapter")
    model = make_native_reference(root, model_config=chk["config"])
    counts = {}
    for name in ROOTS:
        prefix = name+"."
        values = {k[len(prefix):]:v for k,v in chk["weight"].items() if k.startswith(prefix)}
        if not values:
            raise ValueError("Missing native reference section: "+name)
        module = getattr(model,name)
        expected = set(module.state_dict())
        check(set(values)==expected, "Tensor names differ in "+name)
        module.load_state_dict(values, strict=True)
        counts[name] = len(values)
    return model, counts, chk["config"]["data"]["filter_length"]//2+1


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("tts_source",type=Path)
    p.add_argument("checkpoint",type=Path)
    args = p.parse_args()
    baseline = native_prompt_runner(args.tts_source)
    torch.set_num_threads(2)
    torch.manual_seed(7937)
    model, counts, channels = load_reference_only(args.root.resolve(),args.checkpoint)
    results = []
    all_exact = True
    with torch.no_grad():
        for seconds in (3,6,10):
            prompt = {"prompt_semantic":torch.randint(1024,(seconds*25,)),
                      "phones":torch.randint(60,(seconds*6,)).tolist(),
                      "refer_spec":[(torch.randn(1,channels,seconds*50).abs(),None)]}
            engine = SimpleNamespace(prompt_cache=prompt,configs=SimpleNamespace(device="cpu"),
                                     precision=torch.float32,vits_model=model)
            memo = CPUPromptReferenceMemo()
            rng = torch.random.get_rng_state()
            first = memo.get(model,prompt)
            direct, hit = [], []
            cache_pairs_ok = stock_pairs_ok = 0
            stock_first = None
            worst_cache_max = worst_stock_max = 0.0
            max_cache_bit_changes = max_stock_bit_changes = 0
            for index in range(6):
                # Alternate order to avoid systematically advantaging the second call.
                steps = [("direct",lambda:baseline(engine)),("hit",lambda:memo.get(model,prompt))]
                if index % 2:
                    steps.reverse()
                outputs = {}
                for name, fn in steps:
                    start = time.perf_counter_ns()
                    outputs[name] = fn()
                    (direct if name=="direct" else hit).append((time.perf_counter_ns()-start)/1e6)
                check(all(torch.isfinite(x).all() for x in outputs["direct"]), "Nonfinite stock features")
                reference = outputs["direct"]
                cached = outputs["hit"]
                if stock_first is None:
                    stock_first = tuple(x.clone() for x in reference)
                cache_bit_changes = sum(int((x.contiguous().view(torch.int32) != y.contiguous().view(torch.int32)).sum())
                                        for x,y in zip(reference,cached))
                stock_bit_changes = sum(int((x.contiguous().view(torch.int32) != y.contiguous().view(torch.int32)).sum())
                                        for x,y in zip(reference,stock_first))
                max_cache_bit_changes = max(max_cache_bit_changes,cache_bit_changes)
                max_stock_bit_changes = max(max_stock_bit_changes,stock_bit_changes)
                worst_cache_max = max(worst_cache_max,max(float((x-y).abs().max()) for x,y in zip(reference,cached)))
                worst_stock_max = max(worst_stock_max,max(float((x-y).abs().max()) for x,y in zip(reference,stock_first)))
                cache_pairs_ok += cache_bit_changes==0
                stock_pairs_ok += stock_bit_changes==0
            check(memo.hits==6, "Expected all warm pairs to hit")
            check(torch.equal(rng,torch.random.get_rng_state()), "Reference CPU RNG changed")
            prompt["phones"][0] = (prompt["phones"][0]+1)%60
            amended = memo.get(model,prompt)
            check(memo.hits==6,"Prompt text change reused a result")
            mutated_exact = all(equal_fp32_bits(x,y) for x,y in zip(amended,baseline(engine)))
            check(not equal_fp32_bits(first[0],amended[0]),"Fixture must respond to phone change")
            exact = cache_pairs_ok==6 and stock_pairs_ok==6 and mutated_exact
            all_exact = all_exact and exact
            record = {"nominal_seconds":seconds, "warm_pairs":6, "cache_exact_pairs":cache_pairs_ok,
                      "stock_self_exact_pairs_including_anchor":stock_pairs_ok, "changed_prompt_bit_exact":mutated_exact,
                      "worst_cache_value_delta":worst_cache_max,"worst_stock_self_value_delta":worst_stock_max,
                      "max_cache_bit_changes":max_cache_bit_changes,"max_stock_self_bit_changes":max_stock_bit_changes}
            if exact:
                record.update(reference_direct_cpu_p50_ms=statistics.median(direct),
                              reference_cache_cpu_p50_ms=statistics.median(hit))
            results.append(record)
    print(json.dumps({"checkpoint_sha256":EXPECTED,"reference_state_entries":counts,
                      "torch":torch.__version__,"scope":"Official trained S2 reference weights and synthetic prompt inputs; CPU reference features only",
                      "exact_gate":all_exact,"cases":results},indent=2,allow_nan=False))
    if not all_exact:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
