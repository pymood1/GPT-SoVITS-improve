# V39: independent Seoul Corpus replication result

**Do not adopt the preregistered S1-only switch.** The prior small improvement under fixed baseline S2 failed to replicate; on this fresh corpus the two ASRs disagreed and both had worse p90. No changes to weights, defaults, or release status.

[Actions 47270822273](https://github.com/pymood1/GPT-SoVITS-improve/actions/runs/47270822273), job 144832820894, artifact 15811074918; executable 47e94b09334c82c94a673772a7ac6d58787e2968. Exact matching of both source pins and selection SHA; scorer panel ec80eb71ea8fef2085aed0389b7440000f91c3ddb71becef38b87b49e17989ff. Eight fresh adult speakers, eight exact uncrossed PCM controls, same pinned checkpoints and two ASRs, 40 scored waves and 87 reference characters each, no denominator mismatch, no training. Same RNG start per target, not the same individual samples for unequal latent shapes. See [method and licensing](s1-v39-seoul-factorial-method.md); noncommercial, output only numeric results.

| S1 / S2 | Whisper edits / p90 / severe | XLS-R edits / p90 / severe | Voice cosine |
|---|---:|---:|---:|
| Raw control | 15 / 40.50% / 0 | 33 / 71.50% / 2 | n/a |
| Base / base | 8 / 23.00% / 0 | 31 / 69.00% / 3 | .6380 |
| High / base (primary) | 25 / 82.50% / 2 | 29 / 95.00% / 3 | .6333 |
| Base / high | 4 / 13.00% / 0 | 34 / 70.67% / 3 | .6427 |
| High / high (exploratory) | 5 / 18.73% / 0 | 27 / 62.00% / 3 | .6288 |

With baseline S2 fixed, high-overlap S1 changes Whisper micro CER 9.20→28.74% (+17 edits) and XLS-R 35.63→33.33% (−2 edits); leave-one-speaker-out edit deltas +9…+18 and −7…+2. Corresponding V38 old-panel deltas were −1/−2. For the other fixed-condition contrasts (Whisper/XLS-R edits): change S1 at high S2 +1/−7, change S2 at baseline S1 −4/+3, change S2 at high S1 −20/−2. Interaction −16/−5 (V38 +9/−4). Both detectors agree on the direction of the interaction here, but the sign did not replicate for Whisper across corpora; this is conditional, not one broken stage.

Post-hoc high/high vs base/base improved on this panel (−3/−4 edits, leave-one-speaker-out −5…−2 and −7…−1, speaker cosine −.00914, p90 down in both). It is not a candidate accepted by the preregistered rule, and both-ASR direction failed in V37/V38. Do not chase the favorable cell in this panel by changing the rule.

Next diagnostic priority: the user's audible hiss/artifact concern, which CER does not measure. Start off-GPU with a preregistered signal-level sensitivity battery for level-matched clean speech, injected stationary broadband noise, and bandwidth-loss/level-change/short-dropout controls. Measure tail/silence-floor separately from speech-band periodicity and intelligibility. Don't adopt a processor, output sample rate, or checkpoint from an injected-noise test, and don't assume all low-energy content is noise. Before any S2 treatment, require localized corroboration on real held-out material and listening before release.
