# V44: how sensitive was the original V1 versus stock result to seed choice?

Reanalysis of the completed [locked ten-seed panel](s1-v44-release-benchmark-result.md), Actions 47358808413, artifact 15866669133. Negative differences favor V1. Each seed rendered the **same four** reference/target cases; omitting seeds is not equivalent to holding out speakers or utterances.

| Recognizer | V1 minus stock CER | Omit any one seed | Omit any two seeds | Paired clips: improved / tied / worse |
| --- | ---: | ---: | ---: | ---: |
| Whisper | +0.47 pp | 0.00 to +0.78 pp | −0.58 to +1.16 pp | 5 / 29 / 6 |
| XLS-R | −2.33 pp | −3.36 to −1.03 pp | −4.65 to +0.58 pp | 20 / 8 / 12 |

Ranges enumerate all 10 one-seed omissions and all 45 two-seed omissions. They are sensitivity checks, **not** confidence intervals or grounds to discard seeds. The XLS-R improvement remains under every one-seed omission but can reverse under a two-seed omission. Its worst-seed p90 worsens from 82.33% to 88.00% despite fewer severe cases overall. Whisper ties on 29/40 comparisons. Unmodified human target controls had 13.95% Whisper CER and 37.21% XLS-R CER, so small ASR deltas alone do not establish human quality. The two recognizers disagree on the direction of the pooled effect, speaker similarity declined, and this report has no listening evidence. Stock stays the default.

## Next quality assessment (distinct from exact-speed work)

1. Lock held-out speaker/reference blocks before looking at candidate scores; use new speakers *and* new utterances where the license and released split allow. Keep repetitions/seeds within each block, and report paired per-block deltas and leave-one-speaker-out sensitivity, not 40 independent votes. The V44 aggregate artifact omits case-level rows, so a speaker-cluster interval cannot be reconstructed retrospectively.
2. Score both ASRs against real human target controls for the same locked blocks. Retain recognizer disagreement, severe-error counts, and per-block tails; do not use one ASR as training and promotion target. Track speaker similarity separately from speech accuracy.
3. Predeclare difficult cases (short lines, longer turns, numerals/mixed-language, perceived instability) and listen blind to a subset of agreed and disagreed examples. The pitch tool is a diagnostic, not a replacement for listening. Publish aggregate results only unless audio is separately authorized and appropriate to share.

[Numeric record](s1-v44-seed-sensitivity.json). No new GPU experiment or release change accompanies this audit.
