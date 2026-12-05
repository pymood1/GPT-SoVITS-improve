# V28: check whether eos4 actually improved S1

V27 failure subset CER 26.32% -> 12.28% with oracle semantics, dominated by one 29-token early termination. This is not evidence that stock S1v3 is defective. Do not add EOS guards before measuring the original model.

Use every V24 case (8 reference speakers x 2 targets x 2 existing seeds), exact same S1v3 checkpoint and public V5dev S2/vocoder, FP32, same frontend, generation seed, CFG 1.3, 32 Euler steps and .875 noise. Compare stock_raw, stock_gain, eos4_raw, eos4_gain. Gain only for naturally quiet input below -36 dBFS using the V26 gain-only candidate; no new S2 weights. Report gain coverage; if none, S2 result is inconclusive. S1 comparison uses raw vs raw; gain comparison holds token digest fixed. Require eos4 raw token and duration replay parity for every case. No target audio in generation. Target duration is used only for evaluation.

Report per-seed and pooled CER, speaker score, extreme short/long duration, stop reason and cap hits. Inspect matched cases before any decision. Prioritize stock S1 if eos4 does not give reproducible practical benefit. This is retrospective public data, not private V1/V2 validation; no independent ASR or listening yet. Main untouched.
