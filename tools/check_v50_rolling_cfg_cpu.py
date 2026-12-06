"""Exercise the actual stock rolling-mel loop with test-sized chunks on CPU.

Only the size cap is shortened in this fixture. No suggested inference setting.
"""
import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from check_v50_full_cfm_cfg_cpu import full_model, node_exec, source
from v50_cfg_step_reuse_lab import bitwise, reuse_cpu_step


def test_rolling(cfm, native, steps):
    ext = {"torch": torch, "V5_REFERENCE_FRAMES": 500, "V5_TOTAL_CHUNK_FRAMES": 1000,
           "V5_ROLLING_TAIL_FRAMES": 32, "V5_MAX_TARGET_CHUNK_FRAMES": 12}
    node_exec(source(native,"models_v5.py"), "synthesize_v5_mel", ext)
    synthesize = ext["synthesize_v5_mel"]
    model = SimpleNamespace(cfm=cfm, version="v5dev")
    ref_features = torch.randn(1,512,13)
    target_features = torch.randn(1,512,29)
    ref_mel = torch.randn(1,100,13)
    original = cfm.inference

    def render(use_reuse, seed):
        rows = []
        def record(mu,lengths,prompt,steps,inference_cfg_rate):
            out = original(mu,lengths,prompt,steps,inference_cfg_rate=inference_cfg_rate)
            rows.append((mu.shape[1],prompt.clone(),out.clone()))
            return out
        with torch.random.fork_rng(devices=[]), patch.object(cfm,"inference",record):
            torch.manual_seed(seed)
            if use_reuse:
                with reuse_cpu_step(cfm.estimator) as stats:
                    mel_features = synthesize(model,ref_features,target_features,ref_mel,steps,1.30)
                assert stats.hits == 23*steps*3 and stats.matched_steps == steps*3 and not stats.misses
            else:
                mel_features = synthesize(model,ref_features,target_features,ref_mel,steps,1.30)
            return rows,mel_features,torch.random.get_rng_state()

    before = torch.random.get_rng_state()
    stock,out_stock,rng_stock = render(False,2027)
    adjusted,out_adjusted,rng_adjusted = render(True,2027)
    repeat,out_repeat,rng_repeat = render(True,2027)
    assert torch.equal(before,torch.random.get_rng_state())
    assert torch.equal(rng_stock,rng_adjusted) and torch.equal(rng_stock,rng_repeat)
    assert bitwise(out_stock,out_adjusted) and bitwise(out_stock,out_repeat)
    assert out_stock.shape[-1] == 29 and torch.isfinite(out_stock).all()
    assert len(stock)==len(adjusted)==len(repeat)==3
    for (n,p,x),(n2,p2,x2),(n3,p3,x3) in zip(stock,adjusted,repeat):
        assert n==n2==n3 and bitwise(p,p2) and bitwise(p,p3) and bitwise(x,x2) and bitwise(x,x3)
    assert all(not bitwise(a[1],b[1]) for a,b in zip(stock,stock[1:])), "Fixture did not exercise distinct rolling prompts"
    return dict(chunks=3,test_target_cap_frames=12,stock_default_cap_frames=640,
                reference_frames=13,target_frames=29,steps=steps,projections_reused_per_candidate=23*steps*3,
                cfm_outputs_exact_per_candidate=3,final_features_exact=True,
                matched_candidate_repeats=2,rng_state_exact=True,rolling_state_changed=True,cpu_only=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("native",type=Path)
    p.add_argument("checkpoint",type=Path)
    p.add_argument("--steps",type=int,choices=(4,32),default=32)
    args=p.parse_args()
    os.environ.update(GSV_DBCACHE="off",GSVV5_CFM_STATIC_CACHE="1")
    torch.set_num_threads(2)
    torch.manual_seed(20261206)
    cfm,tensors=full_model(args.native,args.checkpoint)
    with torch.inference_mode():
        report=test_rolling(cfm,args.native,args.steps)
    print(json.dumps(dict(report,trained_cfm_tensors=tensors,torch=torch.__version__,
                          synthetic_features=True,waveform=False),indent=2,allow_nan=False))


if __name__=="__main__":
    main()
