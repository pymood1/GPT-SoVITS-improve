"""One-T4 exact compact-mask dispatch probe; not a whole-TTS speed test."""
import argparse
import json
import torch
import torch.nn.functional as F
from operator_gate import decide, FIXTURES, PAIR_COUNT

def clone_qkv(t,gen):
    return tuple(torch.randn((1,t,16,64),device='cuda',dtype=torch.float32,generator=gen).transpose(1,2) for _ in range(3))

def case(t,pad,seed,repeats,trace):
    gen=torch.Generator(device='cuda').manual_seed(seed)
    q,k,v=clone_qkv(t,gen)
    mask=(torch.arange(t,device='cuda')<t-pad)[None,None,None,:]
    masks=(mask.expand(1,16,t,t),mask)
    def invoke(i):
        return F.scaled_dot_product_attention(q,k,v,attn_mask=masks[i],dropout_p=0.,is_causal=False)
    def equal(a,b):
        return torch.equal(a.contiguous().view(torch.int32),b.contiguous().view(torch.int32))
    cuda_rng=torch.cuda.get_rng_state()
    cpu_rng=torch.random.get_rng_state()
    local_rng=gen.get_state()
    stock=invoke(0)
    candidate=invoke(1)
    exact=equal(stock,candidate)
    stable=all(equal(stock,invoke(0)) and equal(candidate,invoke(1)) for _ in range(3))
    finite=bool(torch.isfinite(stock).all().item() and torch.isfinite(candidate).all().item())
    max_abs=(candidate-stock).abs().max().item() if finite else None
    del stock,candidate
    metrics=[]
    if exact and stable and finite:
        for _ in range(8):
            invoke(0); invoke(1)
        torch.cuda.synchronize()
        # Reuse the events; don't include their lazy initialization in measurements.
        a,b=(torch.cuda.Event(enable_timing=True) for _ in range(2))
        a.record(); b.record(); b.synchronize()
        for n in range(repeats):
            labels=('stock','compact')
            row={'first': labels[n%2]}
            for i in (n%2,1-n%2):
                a.record()
                one=invoke(i)
                b.record()
                b.synchronize()
                row[labels[i]]=a.elapsed_time(b)
                del one
            metrics.append(row)
    peak={}
    dispatch={}
    for i,label in enumerate(('stock','compact')):
        torch.cuda.synchronize()
        base=torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        x=invoke(i)
        torch.cuda.synchronize()
        peak[label]=torch.cuda.max_memory_allocated()-base
        del x
        if trace and exact and finite:
            # Keep profiling separate from timing and peak measurement.
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA],profile_memory=False) as p:
                invoke(i)
                torch.cuda.synchronize()
            events=p.events()
            dispatch[label]=dict(
                sdpa_backend=sorted({e.name for e in events if e.name.startswith('aten::_scaled_dot_product')}),
                cuda_kernels=sorted({e.name for e in events if e.device_type == torch.autograd.DeviceType.CUDA}),
            )
    rng_unchanged=all((torch.equal(cuda_rng,torch.cuda.get_rng_state()),
                       torch.equal(cpu_rng,torch.random.get_rng_state()),
                       torch.equal(local_rng,gen.get_state())))
    return dict(frames=t,padding=pad,seed=seed,exact=exact,repeat_exact=stable,
                rng_unchanged=rng_unchanged,finite=finite,max_abs=max_abs,
                incremental_peak_bytes=peak,paired_ms=metrics,dispatch=dispatch)


def main():
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument('--expect-torch',required=True,help='Exact torch build from the matched native runtime')
    args=args.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit('CUDA required; no CPU substitution')
    if torch.cuda.device_count()!=1 or torch.cuda.get_device_name() not in {'Tesla T4','NVIDIA Tesla T4','NVIDIA T4'}:
        raise SystemExit('One logical T4 required to match the stage probe')
    if str(torch.__version__)!=args.expect_torch:
        raise SystemExit(f'Torch build mismatch: {torch.__version__}')
    # Match the explicit settings in the pinned TTS seed path.
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    if torch.backends.cuda.matmul.allow_tf32 or torch.get_float32_matmul_precision()!='highest':
        raise SystemExit('Expected native FP32 highest precision without TF32')
    with torch.inference_mode():
        rows=[case(*fixture,PAIR_COUNT,True) for fixture in FIXTURES]
    report=dict(device=torch.cuda.get_device_name(),torch=str(torch.__version__),
      cuda=torch.version.cuda,tf32=torch.backends.cuda.matmul.allow_tf32,
      cudnn_tf32=torch.backends.cudnn.allow_tf32,
      sdpa_policy={k: getattr(torch.backends.cuda,k+'_sdp_enabled')()
                   for k in ('flash','mem_efficient','math','cudnn')},
      isolated_operator_only=True, rows=rows)
    try:
        report['gate']=decide(rows)
    except ValueError as e:
        report['gate']=dict(decision='invalid_evidence',advance=False,error=str(e))
    print(json.dumps(report,indent=2,allow_nan=False))
    if report['gate']['decision'] in {'invalid_evidence','reject_parity'}:
        raise SystemExit(1)
if __name__=='__main__':
    main()
