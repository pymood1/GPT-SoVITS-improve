# Native S1 stop diagnosis (2026-11-29)

V26 existing kernel 46255885879 was re-observed without GPU push via observer run 46270628250 (new observe job 141372495897): at 14:09:42 UTC still queued, no worker progress. Do not resubmit.

Source inspection: GPT_SoVITS/AR/models/t2s_model.py infer_panel_naive suppresses EOS during indices 0..10, then stops if raw/possibly sampler-mutated logits argmax equals EOS OR sampled ID equals EOS. On either condition the last sampled token is removed. A non-EOS sample can therefore still terminate the sequence. This is a native behavior, not yet proof of the V24 outlier's cause. Earlier EOS bias research used different English checkpoints; do not assume its conclusions transfer to Korean EOS4.

Added research-only tools/s1_native_stop_trace.py: capture pre/post sampler argmax, sampled EOS, raw EOS probability and configured/loop stop reason without changing output or RNG. Intended for exact V24 ref5 target1 seed 20261130 and matched normal controls; compare oracle semantic and duration-aware candidate only after attribution. No actual model run yet. Trace overhead excludes use for speed measurements. CPU fixture tests and cleanup checks wired to shared regression; no runtime/main change, no GPU submission.
