# V27 Korean native/oracle replay worker (2026-11-29)

V24 has 10 nonzero-error baseline cases and six clean cases per seed. Use four failures (extreme duration prioritized, then CER) and four clean controls per seed, preferentially from same speakers. 16 selected seed/target cases total; 32 synthesis files per raw/level variant if run. Source SHA and case grid checked. No new GPU submission.

The existing factorial worker now has opt-in --replay-result pointing to V24's original terminal JSON, using the original V24 manifest and seed-specific EOS4 weights. It requires exact native token SHA and output duration parity before considering the oracle comparison. S2 CFG 1.3, Euler32, .875 noise, same raw reference and prompt, same per-case seed. Oracle target tokens are extracted from actual target audio via SSL/quantizer solely for diagnosis; impossible as a deployment input. New stop-reason trace captures argmax-only vs sampled EOS. Keep original failure if exact replay fails; do not infer causality across different checkpoints.

Worker preparation only, no actual TTS run or ASR/SV scoring yet. Next wire bounded Kaggle launcher and scoring if needed after V26 terminal state. Do not confuse retrospective selected examples with independent evaluation. Main and the already-pinned V26 GPU code are untouched.
