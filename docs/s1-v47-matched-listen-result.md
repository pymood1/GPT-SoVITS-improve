# V47: historical matched listening WAVs, no replicated quiet-window line

[CPU run 47424783780](https://github.com/pymood1/GPT-SoVITS-improve/actions/runs/47424783780) recovered the exact eight same-text, same-reference, same-seed teacher/round14 pairs from [archived listening run 45840975381](https://github.com/pymood1/GPT-SoVITS-improve/actions/runs/45840975381). No synthesis or raw redistribution. Four sizes match the trial attachments, not cryptographic evidence that those bytes are the same.

| Descriptive persistent-line presence | Teacher | Round14 | Round14-only pairs | Teacher-only pairs |
|---|---:|---:|---:|---:|
| 504 Hz, all interior frames | 5/8 | 5/8 | 2/8 | 2/8 |
| 616 Hz, all interior frames | 4/8 | 3/8 | 1/8 | 2/8 |
| 504 or 616 Hz, low-energy subset | 0/8 | 0/8 | 0/8 | 0/8 |

Only **two** matched pairs had enough low-energy support for the high-band statistic, and round14 was −1.98 and −1.58 dB relative to teacher on that measure. This is too little support, and those windows are not manually verified pauses. A lower ratio can also be due to duller active sounds. The result does not establish improved noise or an absence of audible problems. No listener evaluation was performed.

Stop treating the 504/616 Hz observations as likely standalone treatment targets. Prefer a blinded matched listening pass with temporal marks; distinguish breath/fricative, voicing/digital artifact, and tonal/wideband noise before proposing a filter. Neither this old S1 comparison nor the acoustic intervention changes the stock/v1 benchmark or release choice.
