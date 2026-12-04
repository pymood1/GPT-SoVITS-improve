# V37: overlapping Korean reference phones in native v5dev

Do not adopt the phone-overlap reference rule. Voice similarity improved on this screen, but the two recognizers disagreed on pooled error, and the 90th-percentile error increased for both. No training, model change, or bulk generation.

[Actions 47241809167](https://github.com/pymood1/GPT-SoVITS-improve/actions/runs/47241809167), job 144737403349, completed artifact 15794690064. Code b0cab31f3ba73cfcc1ef44d042a4f84ff992b21f, request a50f59f8ce0e0b9a5feae546591a193cb4ff0948. Exact preflight selection 5bfd037b973755654da540192ebcf0f52ae6cec0b1f06ab20e7763bd27fbb481, scoring panel 7f1f47cf98ce92bd523a94e6f7cd8341d6e55875de100d4eaaeb413cbc02d2cc. Native v5dev TTS.run: eight independent Korean speakers, one target per speaker, same-speaker stable-hash baseline versus a same-speaker duration-matched reference with at least 0.10 higher target phone-bigram coverage. Matched seed plus identical FP32 decoding config, 32 steps and CFG 1.30. All 24 waves, 130 reference characters per ASR. Checkpoint and ASR pins verified.

| ASR | Raw, baseline, overlap errors | Baseline → overlap micro CER | Baseline → overlap p90 | Severe count |
|---|---|---|---|---|
| Whisper | 24, 7, 13 | 5.38% → 10.00% | 20.63% → 31.00% | 0 → 0 |
| XLS-R | 30, 39, 36 | 30.00% → 27.69% | 44.54% → 45.83% | 1 → 1 |

Speaker cosine against the real target improved 0.7441 → 0.7715, which is not naturalness. In safe case-ID order, paired edit deltas (overlap minus baseline) are Whisper [1,0,-2,-2,9,0,0,0], XLS-R [-1,-2,0,1,0,2,-1,-2]. No shared improved or shared worsened case; two moved in opposite directions. Leave-one-speaker-out ranges −3…+8 and −5…−1 edit counts respectively. The largest Whisper regression is 9 edits on one target, with XLS-R unchanged; durations 4.58 s vs 4.38 s do not support diagnosing gross truncation from duration alone. Raw ASR results are controls, not evidence synthetic speech is more natural than actual speech.

## Next diagnostic (not a reference-selection tuning sweep)

V37 changed both S1 continuation and S2 acoustic conditioning. First verify CPU-side that the native S1 trace can be intercepted without altering semantics, stop handling, seeding, cache/order, or synthesis outputs. An eligible follow-up on these exact eight cases is diagnostic only: capture the native baseline/overlap continuation once each, then render the 2×2 native-continuation × reference-conditioning counterfactuals with matched render noise, using uncrossed replay as a fidelity guard. Analyze per-case edit counts and recognizer directions for fixed-reference versus fixed-continuation contrasts. Keep the disagreeing cases and ties; waveform duration and speaker cosine are secondary controls. If uncrossed replay does not faithfully reconstruct the native comparison, report it as uncontrolled, not as a causal result. Any later fix needs a genuinely fresh locked holdout with listening and both ASR/tail checks before promotion.
