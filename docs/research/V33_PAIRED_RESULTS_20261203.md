# V33: real-audio tokens did not improve intelligibility on the new panel

[Completed independent discovery run](https://github.com/pymood1/GPT-SoVITS-improve/actions/runs/47096374397); aggregate artifact 15714497504. Sixteen distinct held-out CV22 speakers, 11 short and five mid phone-band cases, 192 reference characters per recognizer and arm. All 48 waveforms scored in both recognizers with zero denominator mismatches. Checkpoints and fixed renderer matched the planned comparison; the S1 arm used stock S1v3. No training, listening test or release change.

| Recognizer / arm | Error count | Micro CER | p90 | CER ≥ 50% |
| --- | ---: | ---: | ---: | ---: |
| Whisper / raw | 13 | 6.77% | 26.79% | 1 |
| Whisper / oracle | 72 | 37.50% | 93.75% | 6 |
| Whisper / native | 12 | 6.25% | 29.29% | 0 |
| XLS-R / raw | 66 | 34.38% | 87.50% | 6 |
| XLS-R / oracle | 106 | 55.21% | 112.50% | 11 |
| XLS-R / native | 86 | 44.79% | 86.67% | 8 |

Raw → oracle worsened 8/16 by Whisper and 10/16 by XLS-R, with six overlapping worsenings. Oracle → native improved 10/16 and 9/16, with six overlapping improvements and **zero overlapping worsenings**. These are directional checks, not joint severe-error counts, which the artifact does not identify per case. Oracle durations were 98.15–99.81% of raw across the panel, ruling out a gross systematic duration shift in that arm, not timing errors inside the utterance. Mean speaker cosine against the real target (not the conditioning speaker) fell from .552 oracle to .447 native. Target speakers were intentionally different from conditioning speakers, so higher target similarity is not automatically better voice cloning. XLS-R raw CER baseline is already high; use both scorers, not XLS-R alone.

**Decision:** this does not generalize V27's selected failure pattern to this independent set. It does not prove S1 is lossless or identify whether the oracle weakness comes from how we extract true-utterance tokens, cross-speaker conditioning, or renderer reliance on the training distribution. Do not introduce an S1 retry policy, promote a checkpoint, or loosen V32 thresholds on this evidence.

## Next isolated comparison

V33's oracle uses direct 16-kHz mono input to HuBERT. The repository's `GPT_SoVITS/prepare_datasets/2-get-hubert-wav32k.py` instead mixes peak-normalized and original waveform gain before SSL extraction; the inference prompt path uses its own right-padding. These are concrete mismatches, not demonstrated causes. First measure whether a **gain-only** intervention changes tokens: add a training-style amplitude variant using the repository's gain formula on the same 16-kHz waveform, without altering duration, sample rate, padding, model, text or prompt. Do not call this full training-path parity (the training code computes the peak at 32 kHz). Log gain and token equality/disagreement on synthetic fixtures locally; on the locked V33 panel compare the unchanged oracle versus amplitude variant, with shared renderer seeds and unchanged raw/native reference data. Include controls where both ASRs agreed oracle was not worse; no case selection on the new scores. A gain effect warrants verification on fresh held-out cases. If gain does not improve both scores or changes speaker similarity adversely, next isolate same-speaker versus cross-speaker conditioning with distinct prompt text; do not vary both factors in the primary comparison.
