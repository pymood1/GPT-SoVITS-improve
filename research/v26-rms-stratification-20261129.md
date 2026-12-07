# V26 offline RMS interaction audit

2026-11-29 KST. Main verified unchanged at c8f0f21f0a6e67475bb8e297a4454812f9af68a6. Research parent fdf0db92e296ef7453485f509a0d2cc16ef9e74b. Latest workflows completed; no new GPU submission. Kaggle V25 terminal result recovered previously, current quota unknown.

Reparsed original terminal JSON from V24 job 140864131881 and V25 job 141143934303. Compare gain13 (-23 dB target) against cfg13 (raw), holding CFG, schedule and tokens fixed. Aggregate both seeds and targets per speaker. CER delta is micro CER within speaker; SV delta is mean cosine difference. Negative CER delta is good. Pearson correlations of original RMS dB with CER delta: V24 -0.507, V25 +0.112, pooled -0.087. SV delta correlations: -0.553, -0.645, pooled -0.579. Exploratory, n=8 per run; not causal or confirmatory.

| Run | Ref | RMS dB | CER delta pp | SV delta |
|---|---:|---:|---:|---:|
|24|1|-28.61|0|+.00156|
|24|2|-37.44|+.667|+.02267|
|24|3|-34.24|0|-.00073|
|24|4|-31.22|+1.667|+.00181|
|24|5|-26.95|0|-.01025|
|24|6|-21.28|0|+.00070|
|24|7|-24.12|-.694|+.00368|
|24|8|-25.77|0|+.00160|
|25|1|-24.94|0|-.00614|
|25|2|-30.53|+.685|-.00210|
|25|3|-31.27|+6.338|-.00994|
|25|4|-37.74|0|+.02415|
|25|5|-28.02|-.568|+.00127|
|25|6|-34.69|-1.429|+.01245|
|25|7|-35.23|+1.235|+.00028|
|25|8|-24.87|+2.083|+.00143|

Exploratory counterfactual: only apply existing gain13 when RMS below -36 dB. Two of 16 speakers selected, both SV gains >.022, CER deltas +.667 and 0 pp. Across all 16 equal-weight speaker clusters this yields SV +.0029261, CER +.04167 pp. This is a retrospective routing simulation, NOT a new synthesis result. Threshold selected after inspecting data; do not deploy or claim generalization. Raw reference remains default.

Next: independent fresh speaker trial with predeclared -36 dB gate, deliberately recruit quiet and ordinary references, compare raw vs full gain vs capped +6 dB gain with CFG 1.3 full schedule, retain fixed semantic tokens and matched noise. Report quiet-stratum and population-weighted metrics separately; no threshold tuning on validation set. Consider active speech RMS vs whole-clip RMS as separate covariate (silence confounding). Prioritize quality before speed; no V2 promotion until blinded listening and matched V1 comparison. Existing V24/V25 source waveforms remain useful for listening. Verify quota and no active kernel before GPU request.
