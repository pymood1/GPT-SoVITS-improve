# V46 reference tone transfer: inputs verified, output not consistent

[Actions 47409142208](https://github.com/pymood1/GPT-SoVITS-improve/actions/runs/47409142208), artifact 15884815556. [Method](s1-v46-polarity-output-method.md). Stock v5dev on four prelocked Korean cases, 24 native calls, both controls verified for all four: exact no-op PCM and detectable fixed −18 dB tags in the true cached reference. V45 was a separate read-only run.

| Probe | Own vs clean | Own vs other tag | Other tag vs clean |
|---|---:|---:|---:|
| 504 Hz | −0.85 to +3.54 dB | +2.80 to +9.34 dB | −7.11 to +0.05 dB |
| 616 Hz | +0.49 to +9.83 dB | +3.09 to +8.90 dB | −7.00 to +0.92 dB |

**2/4** cases reached +3 dB against both baselines for both frequencies, below the prespecified **3/4** criterion. This is mixed evidence under a controlled perturbation. The other-tag arm at times lowered the line independently, so own-versus-other alone would overstate transfer. The ranges cannot be combined into synthetic cases, and the experiment neither identifies nor rules out the cause of a natural noise artifact. There is no audio-quality or release change.

Do not tune these doses again on this panel. To act on the original listening problem, work from matched same-text, same-reference outputs and locate short audible spans against an unprocessed baseline before choosing a pause/voicing/noise metric. Where actual comparison audio is unavailable, distinguish signal analysis from listener confirmation and do not redistribute noncommercial corpus-derived clips.
