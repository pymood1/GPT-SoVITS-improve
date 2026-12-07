# Practical V2 decision checkpoint — 2026-11-29

## Goal and current constraint
Ship a usable improvement over the actual private stable V1, not a higher experiment number. Main c8f0f21f0a6e67475bb8e297a4454812f9af68a6 remains unchanged. The actual V1 runtime is 530c5feff4ac39c30b2da30bf7298f1e77b3060b; S1v3, private V5dev rank32 LoRA scaled .75, FP32, 48kHz, 32 steps, CFG 1.30, Mean OFF. Existing V1 3-case smoke CER is NOT comparable to public V24/V25. No V2 bundle validated yet.

V26 kernel 46255885879 completed and was recovered; see terminal evidence below. V27 launcher CPU run 46271943169 passed; it is not submitted. No duplicate GPU push. New evidence must change a decision, not just generate a report.

## Prioritized route
1. Recover V26 existing run, assess quiet-raw vs correction; if no consistent improvement, stop pursuing gain rather than tuning more thresholds.
2. V27 32-wave native/oracle replay only if needed for diagnosis: exact failed-token reproduction required. If oracle repairs severe content, focus on S1 generation; if not, investigate shared S2/quantization/ASR. Retrospective evidence only. No universal EOS gate based on one outlier.
3. Select at most one quality candidate at a time, not a new experimental architecture by default. Public frozen-checkpoint results cannot establish benefit on the private V1 S2 LoRA. Verify compatibility with actual V1 semantic codebook and conditioning. Keep existing V1 as control and rollback.
4. Direct practical comparison: use pinned V1 runtime and existing private bundle in user's authorized environment; identical three saved references, five or more held-out Korean sentences (include short, long, punctuation), two seeds, Mean OFF, 48 kHz, same hardware/scorer, 30+ pairs. Candidate changes only the chosen factor. Do not upload private WAVs or transcripts to Git. Record runtime and bundle SHA, opaque case hashes and scoring fingerprint. Randomize paired clips for human evaluation; judge completeness, resemblance, artifacts/noise and naturalness, then unblind. Measure RTF separately from diagnostic tracing.
5. Only package private V2 after paired objective screen and listening show no material regressions and useful improvement. Preserve V1 zip and pinned runtime; use a separate release branch and PR for main pointer.

## Offline release evidence tool
tools/audit_s1_practical_release.py --source private-comparison.json --output private-audit.json. Checks pinned V1 runtime, model/condition provenance fields, matched reference/text/seed Cartesian grid, consistent scorer and denominators, counts failed outputs as omissions, reports CER/SV/RTF and newly failed cases. Proposed screening margins: +0.5 CER percentage points and -0.005 cosine maximum regression; no additional failures/severe artifacts. These are engineering screening choices, not statistical equivalence or a listening threshold. Passing only admits human listening; never automatically promotes. Hashes are metadata attestations, not verification of inaccessible private bundle bytes. Existing shared CPU suite exercises synthetic fixtures. Actual direct V1 comparison still requires authorized private bundle and GPU; not completed here.

No new GPU request, no change to main or existing GPU job. Stop broadening research after useful candidate validation; no research experiment numbering target.

## Private paired synthesis implementation

`tools/s1_practical_pair_runner.py` now supplies a local-only synthesis path for the actual V1 and a future candidate implementing the same PracticalV5 interface. Verify exact runtime commits, clean tracked files, all manifest file hashes and identical reference audio/transcripts/language; isolate model processes and record failures/RTF. Randomize paired listening files and use per-run keyed opaque IDs instead of plain text hashes. `--prepare-only` validates supplied private inputs without GPU. Run only in authorized environment, with extracted V1/candidate bundles and preinstalled assets; no new cloud request. The `bundle_sha256` field represents the verified manifest SHA (not ZIP SHA). Full ASR/SV score integration and actual candidate bundle remain pending; do not infer a model improvement. CPU fixture checks do not establish GPU compatibility. Keep outputs private, including plan and logs.

## V26 terminal evidence — 2026-11-30

Recovered existing kernel 46255885879 via Actions run 46270628250, observer job 141398497585, result code 0fb93e8dbdbcbfd55507a8168d9967ef491f0b4a. Completed 160/160, 2 GPUs, 2192.17s, fixed token parity true; no training. Pooled CER and mean SV:

| Arm | CER | SV |
|---|---:|---:|
| cfg13 | 7.441% | 0.80294 |
| quiet_raw | 8.076% | 0.79109 |
| quiet_gain13 | 6.261% | 0.80189 |
| quiet_hard | 8.984% | 0.80088 |
| quiet_soft | 9.256% | 0.79503 |

Gain vs quiet raw: 11 improved, 16 tied, 5 worsened paired case error counts. Leave-one-reference-index-out pooled CER delta range -2.429 to -1.209 percentage points (descriptive sensitivity, not a confidence interval). Reference index is the grouping key, not independently verified speaker identity. Artificial attenuation only; no natural quiet/noisy generalization or private V1 comparison. Select gain-only as candidate; do not select hard/soft. Next: verify actual private V1 S2-only conditioning path, implement opt-in bounded gain and paired evaluation; do not normalize S1 prompt or alter stable main. V27 deferred unless residual failure diagnosis changes this decision. No GPU request in this commit; quota unknown.
