# V24 paired audit and V2 research checkpoint (2026-11-29 KST)

## Verified state
- Stable V1 remains on main c8f0f21f0a6e67475bb8e297a4454812f9af68a6, PR #50 merged. Quick checks, tone sandhi regression and Python compatibility checks passed. Do not change main for unvalidated research.
- Research head at audit: 5411c79dcd50c3b5a4d37b17d845036c5c6ac4.
- [V24 run 46107716436](https://github.com/pymood1/GPT-SoVITS-improve/actions/runs/46107716436), job 140864131881, source 27fc4a289f8a437665c9657e8d1743a0a4cf5979, kernel pymood1/gpt-sovits-s1-next-46107716436 (workflow-derived name), artifact 15250043979. The terminal JSON was parsed directly from the job log between S1_NEXT_RESULT_BEGIN and S1_NEXT_RESULT_END. 320/320 rows; 2 T4s; four workers exited 0; fixed-token parity true; 4352.215 s; no model training. Eight reference speakers, two targets and two seeds per arm; 10 arms. Corpus Zeroth train split, fresh relative to recorded earlier splits, pretraining overlap unknown. Source audio 16 kHz; synthesis 48 kHz. No new GPU submission in this audit.

## Recomputed paired metrics
CER is total character errors / total reference characters; SV, seconds and active-HF are row averages. Cluster comparisons aggregate both targets and both seeds for each of eight reference indices. Speaker clusters, not 320 independent samples.

| Arm | CER % | SV | seconds | CER improved/worsened clusters | SV improved clusters |
|---|---:|---:|---:|---:|---:|
| cfg13 | 8.684 | .830085 | 19.508 | baseline | baseline |
| cfg145 | 8.860 | .828261 | 19.571 | 2/2 | 1 |
| cfg16 | 8.860 | .826047 | 19.436 | 1/2 | 1 |
| gain13 | 8.860 | .832714 | 19.524 | 1/2 | 6 |
| gain145 | 9.035 | .832262 | 19.517 | 1/3 | 5 |
| gain16 | 8.246 | .828466 | 19.463 | 2/3 | 4 |
| gain16mid | 9.386 | .826901 | 19.639 | 0/4 | 2 |
| gain16late | 8.333 | .829901 | 17.118 | 2/3 | 3 |
| gain16mild | 9.561 | .827100 | 19.693 | 3/3 | 3 |
| gain16noise | 8.333 | .828645 | 19.672 | 2/4 | 3 |

gain16late = -23 dB target RMS, CFG 1.6 active over normalized solver interval [0.25,1], Euler32, noise .875; 42 average negative evaluations vs 56 baseline (-25%); ~12.25% lower mean generation time. Active-HF .0011274 vs .0011761, not evidence of perceptual noise removal. Seed0 CER 6.49% vs 7.54%, seed1 10.18% vs 9.82%. Per-speaker CER delta (percentage points) for gain16late: 0,+1.333,0,+2.5,0,-.625,+.694,-5.625. Benefit concentrated in a few clusters. Gain13 improves SV for 6/8 clusters but marginally worsens aggregate CER. Raw CFG 1.6 and midpoint16 are not candidates for unconditional promotion. No claim of perceptual quality improvement or production readiness.

## Next bounded V2 unit
- Prefer a focused matched comparison of baseline cfg13, gain13 and gain16late, with an additional late-window CFG 1.3 arm to isolate scheduling vs scale. Use identical prompt/target semantics, common noise, randomized arm ordering, both seeds, fresh speaker groups and stratification by reference RMS. Include actual V1 runtime/config as a separate matched control if compatible assets are available without moving private audio. Do not label public checkpoint results as V1 ZIP performance.
- Test the hypothesis that reference level adjustment is the similarity intervention and negative-estimator scheduling is the speed intervention; their effects may interact. Predefine acceptable CER/SV regressions and evaluate cluster-level paired uncertainty before choosing a deployment candidate. Retain exact per-row score JSON and blinded waveforms. Do not infer noise reduction from spectral proxies; user listening is required before stable promotion.
- Avoid rerunning V24. Reuse existing result artifact while available; if needed use approved KaggleHub single-file recovery with exact code SHA. Check current remote job and quota before a new GPU submission; no direct Kaggle/browser access in this audit, quota unknown. Existing GitHub workflow is PR-triggered and requires an explicit pinned request commit and allowlisted profile; do not submit until code, profile wiring and CPU checks are ready.
- Preserve V1 on main; no V2 ZIP exists from this audit. Continue in research branch. Read AGENTS.md and existing active handoff before runtime modifications; maintain state here or in a newer dated checkpoint. No private audio or credentials in Git.
