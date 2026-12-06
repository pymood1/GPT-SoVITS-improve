"""Fail-closed replay for the first trained v5dev CPU cache discrepancy."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch

from bench_stock_v5dev_reference_encoder_cpu import equal_fp32_bits, check
from check_stock_v5dev_prompt_reference_cpu import native_prompt_runner
from check_stock_v5dev_trained_reference_cpu import load_reference_only
from stock_v5dev_prompt_reference_cpu import CPUPromptReferenceMemo


def compare(left, right):
    parts = {}
    for name,x,y in zip(("reference_features","speaker_condition"),left,right):
        same_shape = x.shape==y.shape
        row = {"same_shape":same_shape,"left_dtype":str(x.dtype),"right_dtype":str(y.dtype),
               "left_stride":list(x.stride()),"right_stride":list(y.stride()),
               "fp32_bit_equal":equal_fp32_bits(x,y)}
        if same_shape and x.dtype==y.dtype==torch.float32:
            bad = x.contiguous().view(torch.int32)!=y.contiguous().view(torch.int32)
            finite = torch.isfinite(x) & torch.isfinite(y)
            row.update(bit_mismatches=int(bad.sum()), nonfinite_pairs=int((~finite).sum()),
                       sign_zero_only_mismatches=int((bad & (x==0) & (y==0)).sum()),
                       finite_max_abs_delta=float((x[finite]-y[finite]).abs().max()) if finite.any() else None)
        parts[name] = row
    return parts


def replay(model, channels, baseline, *, repeats=6):
    exact_warm = 0
    with torch.no_grad():
        for seconds in (3,6,10):
            prompt = {"prompt_semantic":torch.randint(1024,(seconds*25,)),
                      "phones":torch.randint(60,(seconds*6,)).tolist(),
                      "refer_spec":[(torch.randn(1,channels,seconds*50).abs(),None)]}
            engine = SimpleNamespace(prompt_cache=prompt, configs=SimpleNamespace(device="cpu"),
                                     precision=torch.float32,vits_model=model)
            memo = CPUPromptReferenceMemo()
            rng = torch.random.get_rng_state()
            cold = memo.get(model,prompt)
            for index in range(repeats):
                order = [("stock",lambda:baseline(engine)),("warm",lambda:memo.get(model,prompt))]
                if index%2:
                    order.reverse()
                outputs = {name: fn() for name,fn in order}
                check(all(torch.isfinite(x).all() for x in outputs["stock"]), "Nonfinite stock features")
                if not all(equal_fp32_bits(x,y) for x,y in zip(outputs["stock"],outputs["warm"])):
                    snapshot = torch.random.get_rng_state()
                    next_stock = baseline(engine)
                    second_stock = baseline(engine)
                    next_hit = memo.get(model,prompt)
                    return {"outcome":"warm_mismatch","nominal_seconds":seconds,"sample_index":index,
                            "warm_pairs_exact_before":exact_warm, "cache_hits":memo.hits,
                            "rng_unchanged":torch.equal(rng,snapshot),
                            "diagnostics_rng_unchanged":torch.equal(snapshot,torch.random.get_rng_state()),
                            "stock_vs_warm":compare(outputs["stock"],outputs["warm"]),
                            "stock_vs_cold":compare(outputs["stock"],cold),
                            "stock_vs_next_stock":compare(outputs["stock"],next_stock),
                            "next_stock_vs_second_stock":compare(next_stock,second_stock),
                            "warm_vs_cold":compare(outputs["warm"],cold),
                            "warm_vs_next_hit":compare(outputs["warm"],next_hit)}
                exact_warm+=1
            check(memo.hits==repeats,"Warm hit count")
            check(torch.equal(rng,torch.random.get_rng_state()),"Stock changed RNG")
            prompt["phones"][0]=(prompt["phones"][0]+1)%60
            changed=memo.get(model,prompt)
            check(memo.hits==repeats,"Invalidation missed a phone edit")
            expected=baseline(engine)
            if not all(equal_fp32_bits(x,y) for x,y in zip(changed,expected)):
                return {"outcome":"post_invalidation_mismatch","nominal_seconds":seconds,
                        "warm_pairs_exact_before":exact_warm,"stock_vs_rematerialized":compare(expected,changed),
                        "stock_vs_stock_repeat":compare(expected,baseline(engine))}
    return {"outcome":"no_mismatch_observed","warm_pairs_exact_before":exact_warm}


def stock_first_replay(model, channels, baseline):
    seconds=3
    prompt={"prompt_semantic":torch.randint(1024,(seconds*25,)),
            "phones":torch.randint(60,(seconds*6,)).tolist(),
            "refer_spec":[(torch.randn(1,channels,seconds*50).abs(),None)]}
    engine=SimpleNamespace(prompt_cache=prompt, configs=SimpleNamespace(device="cpu"),
                           precision=torch.float32,vits_model=model)
    with torch.no_grad():
        rng=torch.random.get_rng_state()
        cold=baseline(engine)
        first_warm=baseline(engine)
        next_warm=baseline(engine)
        final_warm=baseline(engine)
        return {"outcome":"stock_only",
                "rng_unchanged":torch.equal(rng,torch.random.get_rng_state()),
                "stock_cold_vs_warm":compare(cold,first_warm),
                "stock_warm_vs_next":compare(first_warm,next_warm),
                "stock_warm_vs_final":compare(first_warm,final_warm)}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("tts_source",type=Path)
    p.add_argument("checkpoint",type=Path)
    p.add_argument("--stock-only",action="store_true")
    args=p.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(7937)
    model, counts, channels=load_reference_only(args.root.resolve(),args.checkpoint)
    run = stock_first_replay if args.stock_only else replay
    result=run(model,channels,native_prompt_runner(args.tts_source))
    print(json.dumps({"torch":torch.__version__,"threads":torch.get_num_threads(),
                      "mkldnn":torch.backends.mkldnn.enabled,"result":result},indent=2,allow_nan=False))
    if result["outcome"] not in ("no_mismatch_observed","stock_only"):
        raise SystemExit(2)


if __name__=="__main__":
    main()
