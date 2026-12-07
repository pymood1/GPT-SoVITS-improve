# V26 independent evaluation protocol
Status: proposed, not executed. Supersedes CER-only candidate selection, not stable release requirements.
Existing V26: kernel 46255885879, recovery Actions 46270628250; 160 outputs, 32 paired cases per arm. Artificial attenuation only. Private V1 is a separate baseline.
## Design
Reuse existing WAVs if retained in authorized storage; verify artifact hashes and complete case IDs before scheduling GPU. Never upload private audio or transcripts to Git. Compare quiet_gain13 against quiet_raw, with cfg13 as an additional control. Freeze case list, seeds, evaluator versions, text normalization and margins before scoring. Run raw and identical fixed output RMS normalization with peak-safe common target; report clipping and silence separately. Do not normalize reference input for the scoring-only control.
## Evaluators
Development: existing Whisper and ECAPA scores, plus independent Korean CTC wav2vec2 or Conformer checkpoint. Holdout: distinct Korean ASR checkpoint with documented training provenance, WavLM or CAM++ speaker model, and validated synthetic speech MOS estimator. NISQA/DNSMOS are auxiliary noise indicators, not proof of TTS naturalness. Before running, record exact model revision, weight and code licenses, Korean coverage, expected input rate, and domain validation; do not silently substitute an unvalidated checkpoint. Faster-Whisper and Whisper using identical weights count as one evaluator.
## Decision
Report each evaluator separately; pooled CER and paired per-case differences, failures as omissions, speaker cosine and quality scores. Bootstrap reference clusters (not individual clips), report 95% intervals and cluster count; eight reference indices are not verified independent speakers. Existing V26 is retrospective development data, never a final holdout. Freeze independent natural quiet/noisy reference and unseen sentence set before candidate tuning.
Provisional engineering screen: no additional synthesis failures; each ASR CER delta <= +0.5 percentage points, each speaker cosine delta >= -0.005 (calibrate separately per model before use); quality margins must be calibrated on independent controls before scoring, otherwise inconclusive. Require improvement on independent ASR, retained after output-level control, and no material quality regression. Report uncertainty and disagreement; insufficient evidence means no promotion, not equivalence. No weighted aggregate. Human preference remains unverified without listening. Existing stable V1 unchanged.
## Execution order
1. Recover WAV manifest or explicitly document missing artifacts.
2. Validate model availability/licenses and run small CPU smoke tests.
3. Score cached WAVs sequentially per GPU, partition cases across 2 T4 only if needed; avoid resynthesis and duplicate submissions.
4. Report paired raw/normalized results and disagreement, then decide whether a new natural-reference experiment is justified.
No new GPU submission or measured result accompanies this protocol.
