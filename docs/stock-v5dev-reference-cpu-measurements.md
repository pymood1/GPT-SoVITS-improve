# Reference-mel CPU measurements

Run `python tools/bench_stock_v5dev_reference_cpu.py --samples 32 --threads 2`.
This runs the actual reference preprocessing method from the checkout without
loading a model. It times baseline, warm cache hit and a new empty entry in
interleaved order. Other preprocess caches (mel bank, resampler) were warm
before timing. A new entry here is not the application's full cold start.

Two trials on one cloud CPU process environment (two Torch threads, PyTorch
and torchaudio 2.10.0 CPU, librosa 0.11.0): nine combinations of reference
format and length, 32 calls per condition. Both runs verified all 864
reference tensor comparisons per run and request-level hit counts. Warm
hits were 0.036–0.074 ms at the reported medians. Baseline and new-entry
timings were variable between runs; median paired warm savings ranged from
roughly 3–11 ms in the first run and 3.5–25 ms in the second. New-entry
overhead was smaller than the between-run variability; no cold speedup
claim.

This is isolated CPU work, excluding model synthesis, disk loading, API,
network, audio playback and GPU synchronization. It does not estimate
user-visible latency or GPU speed. Keep the native CUDA PCM and actual
latency gate separate before recommending the cache on the user's PC.
