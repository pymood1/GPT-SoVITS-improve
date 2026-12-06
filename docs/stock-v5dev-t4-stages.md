# Stage profiling points to S2 diffusion on T4
[Actions 47649832251](https://github.com/pymood1/GPT-SoVITS-improve/actions/runs/47649832251) used one logical T4, the frozen FP32 v5dev runtime, single serial 48kHz native PCM, 32 steps, CFG 1.3, one licensed Zeroth reference, two targets, two seeds each. Stock repeat and profiler PCM gates passed 4/4 each and both overhead checks passed.

| Input | Unprofiled median | S2 diffusion current-stream interval | Share of profiled request wall time | S1 semantic interval |
| --- | ---: | ---: | ---: | ---: |
| Short | 12.59 s | 10.41 s | 86.0% | 0.86 s |
| Medium | 27.80 s | 24.61 s | 89.0% | 2.02 s |

The host-observed diffusion share was about 84.9% and 88.5%. CUDA current-stream intervals can contain idle time and overlap host intervals; do not treat these as summed kernel time or extrapolate beyond these examples, GPU, fixed inputs, or stock setup. Reference MEL took ~9–10 ms of host time and under 1 ms of current-stream elapsed time in these cases; not a meaningful end-to-end target under this workload.

## Exact candidate, isolated CPU result only
CFM invokes positive and negative DiT at the same timestep and with identical timestep tensor per step. In stock v5dev, the DiT step embedding is absent and branch audio conditioning differs, but per-block and final Ada timestep projections depend only on the same time embedding and the respective block weights. Candidate: reuse each positive branch's **original** same-shape SiLU→Linear result only for its matching negative call, within one CFM step, without sharing branch activations, attention, norm, state updates, CFG arithmetic or noise. Do not batch CFG branches or precompute by changing GEMM shapes; don't use approximate block skips, reduced steps, dtype changes, new attention backend, or cross-request caching.

`check_v50_cfg_modulation_cpu.py --all-blocks` used exact pinned Ada/timestep source and hash-verified stock trained weights upcast to FP32. All 22 block projections plus final head × 32 steps: 736/736 pairs bit-exact across both branches' isolated layer outputs, RNG unchanged; duplicate native Linear invocations in these groups 1472→736. Median isolated CPU work 80.37→43.44 ms per loop iteration (two local CPU threads; synthetic tensors, instrumentation, no full DiT/CFM/WAV, not a GPU or total latency estimate). Projected Ada layers have 140,509,184 FP32 weight entries (model footprint/count, not guaranteed GPU bandwidth traffic). No runtime optimization applied.

Next: construct a request-local scope for branch 0→1 in the pinned CFM loop or equivalent narrow adapter; keep native per-block computation on miss. Bind to the exact estimator, inference precision and branch order, enforce immutable pair state/same timestep and no unexpected branch CFG mode, expose hit counts and never reuse across timesteps/chunks/requests. Verify cleanup on failure and RNG unchanged. First test a whole DiT/CFM feature parity experiment; only after that perform one bounded T4 end-to-end comparison requiring PCM equality on both texts and multiple seeds before claiming a win.
