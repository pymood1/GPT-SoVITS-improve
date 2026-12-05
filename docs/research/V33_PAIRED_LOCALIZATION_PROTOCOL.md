# V33 discovery experiment: raw / oracle / native

## Question
On independent Korean utterances, how much of the recognition failure appears before synthesis (recognizer/domain), when the fixed renderer reconstructs real tokens, or only after substituting generated S1 tokens? This is diagnostic, not a training/release run. V32 checked signal integrity and semantic length on CV22, not the three waveform arms.

## Freeze the panel
Use pinned CV22 independent audio-audit split from V32 (not its calibration split, V31 synthetic data, or V27 retrospective examples). Select one target per audit speaker where feasible, up to 16 total, before generating or scoring any waveforms. Use deterministic seeded ordering with a frozen seed of 20261203 and approximate short/mid coverage across the existing phone bands; record achieved counts. Choose prompt utterances from other speakers, without reusing target text; keep the prompt, text frontend, gains and checkpoint hashes fixed within each pair. Assert speaker and normalized-text separation from the calibration/prompt pool for the evaluation targets; exclude and record any collisions before locking the manifest. This panel is independent for the waveform comparison, not proof of non-overlap with historical pretraining. Preserve more held-out audios for independent validation of future changes.

## Three arms
1. Raw target waveform, passed to both recognizers using the same sample-rate and evaluation level policy applied to renders (retain its source sample rate in the manifest).
2. Oracle render from real target SSL/semantic tokens, same target text.
3. Native render from stock S1 generated tokens, same target text. Use one seed per target case, shared across renderer arms and kept separate from the S1 seed.

Start from the oracle-extraction and fixed-render pattern in tools/s1_ko_replay_diagnostic.py; its V24 token-digest requirement and outcome-based select() must not be reused on the new panel. V27 already saves raw and level-matched renders but does not score the raw target as a third arm. Verify resolver paths and consistent decoding/level treatment in local fixtures before dispatch. Keep references and oracle target tokens out of any deployable path.

## Readout
Report per-ASR micro CER, p90 CER and count of CER >= 0.50, plus identity-paired raw→oracle and oracle→native changes. Freeze recognizer revisions, track per-case reference denominator mismatches, use speaker similarity as a separate guard, and report the three-arm coverage before interpretation. If possible provide speaker-cluster intervals as descriptive evidence only; no model promotion from this small panel. Raw failures are a warning about source/transcript compatibility and ASR, not a reason to exclude cases after scoring. A healthy raw case failing on oracle implicates rendering/conditioning or scorer response to synthesized speech. Healthy raw and oracle with native failing gives stronger evidence for S1 token generation as the added cause. More than one pattern can coexist. Do not weaken V32 thresholds, scale training data, or launch a second GPU run while this one is active.
