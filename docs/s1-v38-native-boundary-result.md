# V38: native S1 continuation × S2 acoustic reference

No production change. The conspicuous Whisper failure is an interaction: for one clip the largest regression occurs when both choices are changed together. The second ASR does not reproduce that regression. A small same-direction improvement with higher-overlap S1 tokens and baseline S2 conditioning is not stable under speaker omission.

[Actions 47252864280](https://github.com/pymood1/GPT-SoVITS-improve/actions/runs/47252864280), job 144772795044, artifact 15803529191, code 8f23518dcbc4fc1ec154d62baffa4cb9619862e5. V37 selection hash 5bfd037b973755654da540192ebcf0f52ae6cec0b1f06ab20e7763bd27fbb481, exact scoring panel 7f1f47cf98ce92bd523a94e6f7cd8341d6e55875de100d4eaaeb413cbc02d2cc. All eight speakers reproduced identical uncrossed PCM before the factorial, 40 scored waves, full coverage and 130 common characters. The controlled cells use the same per-case CFM RNG start, not identical draws of differently shaped tensors. No training; these are reused diagnostic targets, not fresh validation.

| S1 continuation | S2 conditioning | Whisper edits (p90 CER; severe) | XLS-R edits (p90 CER; severe) | Speaker cosine |
|---|---|---:|---:|---:|
| raw control | none | 24 (68.75%; 2) | 30 (33.13%; 0) | n/a |
| baseline | baseline | 7 (20.63%; 0) | 40 (55.17%; 1) | .7411 |
| higher overlap | baseline | 6 (14.87%; 0) | 38 (46.75%; 1) | .7352 |
| baseline | higher overlap | 7 (20.63%; 0) | 41 (50.25%; 1) | .7817 |
| higher overlap | higher overlap | 15 (32.50%; 1) | 35 (45.83%; 1) | .7719 |

Paired effect edit counts (Whisper / XLS-R): change S1 at baseline S2 −1/−2; change S1 at higher-overlap S2 +8/−6; change S2 at baseline S1 0/+1; change S2 at higher-overlap S1 +9/−3. Factorial interaction +9/−4. Same-direction candidate leave-one-speaker-out ranges −3…+1 (Whisper) and −5…0 (XLS-R); fails strict all-omissions improvement. Two clips improve in both ASRs at baseline S2, and one is opposite. Main bad target's interaction +9 Whisper and −6 XLS-R; neither a uniform S1 bug nor an independently confirmed S2 bug. Holding S1 fixed at baseline increases speaker cosine .7411 → .7817 as the acoustic reference changes, but this is not a naturalness measure.

Next do CPU-only source feasibility for a genuinely independent, same-speaker reference panel and distinguish recognition quality from speaker similarity. The old CV22 screen found only nine eligible speakers and consumed eight; do not call the remaining pool a fresh eight-speaker validation panel. Before any new GPU experiment, verify an alternative pinned, accessible Korean corpus has independently eligible speakers, usable reference durations and no prior-audit/training overlap; if unavailable, return the specific data limitation and choose a different research question rather than relaxing the holdout or fitting a sole ASR.
