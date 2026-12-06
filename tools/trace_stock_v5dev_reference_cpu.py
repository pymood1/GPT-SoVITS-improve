"""Localize trained v5dev CPU reference drift; diagnostic hooks only."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch

from check_stock_v5dev_prompt_reference_cpu import native_prompt_runner
from check_stock_v5dev_trained_reference_cpu import load_reference_only
from check_stock_v5dev_reference_discrepancy_cpu import compare
from stock_v5dev_prompt_reference_cpu import CPUPromptReferenceMemo


def run(root, tts, checkpoint, *, stock_first=False):
    model, _, channels = load_reference_only(root,checkpoint)
    direct = native_prompt_runner(tts)
    s=3
    prompt={"prompt_semantic":torch.randint(1024,(s*25,)),
            "phones":torch.randint(60,(s*6,)).tolist(),
            "refer_spec":[(torch.randn(1,channels,s*50).abs(),None)]}
    engine=SimpleNamespace(prompt_cache=prompt,configs=SimpleNamespace(device="cpu"),
                           precision=torch.float32,vits_model=model)
    snapshots={}
    phase=None
    hooks=[]
    def stamp(name, item):
        snapshots[phase][name]=item

    def trace_in(name):
        def hook(_, args):
            stamp(name,args[0])
            if name=="ref_enc.in":
                stamp("ref_enc.mask",args[1])
        return hook

    def trace_out(name):
        def hook(_, args, output):
            stamp(name,output if isinstance(output,torch.Tensor) else output[0])
        return hook

    def trace_decode(*args, **kwargs):
        for name,value in zip(("decode.codes","decode.phones","decode.spec"),args):
            stamp(name,value)
        return original(*args,**kwargs)

    original = model.decode_encp
    model.decode_encp=trace_decode
    stages={"ref_enc":model.ref_enc, "spectral.0.linear":model.ref_enc.spectral[0].fc,
            "spectral.0":model.ref_enc.spectral[0], "spectral.1":model.ref_enc.spectral[1],
            "spectral.3":model.ref_enc.spectral[3], "spectral":model.ref_enc.spectral,
            "temporal.0":model.ref_enc.temporal[0], "temporal":model.ref_enc.temporal,
            "attention":model.ref_enc.slf_attn,"fc":model.ref_enc.fc}
    for name, module in stages.items():
        hooks.append(module.register_forward_pre_hook(trace_in(name+".in")))
        hooks.append(module.register_forward_hook(trace_out(name+".out")))
    try:
        memo=CPUPromptReferenceMemo()
        with torch.no_grad():
            start=torch.random.get_rng_state()
            phase="cold"
            snapshots[phase]={}
            cold=direct(engine) if stock_first else memo.get(model,prompt)
            phase="stock"
            snapshots[phase]={}
            stock=direct(engine)
            extra=None
            if not stock_first:
                phase="memo_hit"
                snapshots[phase]={}
                extra=memo.get(model,prompt)
            same_rng=torch.equal(start,torch.random.get_rng_state())
        names=set(snapshots["cold"])
        if names!=set(snapshots["stock"]):
            raise AssertionError("Mismatched stage traces")
        checks={}
        for name in snapshots["cold"]:
            a=snapshots["cold"][name]
            b=snapshots["stock"][name]
            details=compare((a,a),(b,b))["reference_features"]
            # Integer code/phone inputs use exact tensor value comparison, not FP32 encoding.
            details["values_equal"]=torch.equal(a,b)
            details["storage_mod_64"]=[a.data_ptr()%64,b.data_ptr()%64]
            checks[name]=details
        return {"stock_first":stock_first,"rng_equal":same_rng,"threads":torch.get_num_threads(),
                "mkldnn":torch.backends.mkldnn.enabled,
                "ordered_stages":checks, "cold_vs_stock":compare(cold,stock),
                "hit_vs_cold":compare(extra,cold) if extra is not None else None,
                "cache_hits":memo.hits}
    finally:
        for h in hooks:
            h.remove()
        model.decode_encp=original


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("tts_source",type=Path)
    p.add_argument("checkpoint",type=Path)
    p.add_argument("--stock-first",action="store_true")
    p.add_argument("--disable-mkldnn",action="store_true",help="Diagnostic process only")
    args=p.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(7937)
    if args.disable_mkldnn:
        torch.backends.mkldnn.enabled=False
    print(json.dumps(run(args.root.resolve(),args.tts_source,args.checkpoint,
                         stock_first=args.stock_first),indent=2,allow_nan=False))

if __name__=="__main__":
    main()
