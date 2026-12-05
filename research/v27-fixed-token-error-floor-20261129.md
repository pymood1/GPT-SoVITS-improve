# Fixed-token Korean error floor (offline V24/V25, 2026-11-29)

Reparsed exact terminal JSON from V24 job 140864131881 (run 46107716436, source 27fc4a289f8a437665c9657e8d1743a0a4cf5979) and V25 job 141143934303 (run 46192671432, source 55c3297f81ae378064ff37a528d79c8061a41d79). No fresh GPU submission; 512 existing rows, 64 paired cases, 32 unique speaker-target pairs over two seeds.

| Metric | V24 | V25 |
|---|---:|---:|
| Rows / paired cases | 320 / 32 | 192 / 32 |
| Characters | 1140 | 1172 |
| cfg13 errors | 99 | 92 |
| Observed best-arm errors | 84 | 65 |
| Observed worst-arm errors | 124 | 167 |
| All arms nonzero cases | 19 | 20 |
| All arms zero cases | 9 | 6 |
| Baseline errors in all-arm nonzero cases | 98 | 80 |
| Both seeds all-arm nonzero targets | 8/16 | 9/16 |
| Baseline token cap cases | 0 | 0 |
| Baseline extreme duration cases | 1 | 0 |

V24 seed 20261130 ref5 target1: all ten S2 arms generated exactly 0.1689253761 of true duration; errors 33–34 of 35 characters. No cap hit. This is consistent with a shared duration/semantic failure, including potential premature S1 EOS; not proof of S1 causation. V25 seed 20261201/02 baseline errors 59/33, per-case best-arm 39/26; V24 seed 20261129/30 baseline 43/56, best-arm 30/54. No target had identical token hash across seeds. Both runs have eight speaker clusters; repeat seeds/targets are not independent speakers.

Observed minimum CER V24 7.37%, V25 5.55% vs baseline 8.68%, 7.85%. Choosing best arm using ground truth is hindsight, not an attainable deployment policy. Common ASR errors, target difficulty, shared S2 or vocoder faults remain possible. A single duration outlier does not justify an unconditional EOS change.

Next high-information test after current V26 result: use existing fixed-token failing examples and matched correct examples; compare same S2 settings with (A) existing generated tokens, (B) oracle target semantic tokens for diagnostic only, (C) length-aware S1 generation guard; record token length, EOS position, phonetic alignment, duration and CER, including normal controls. Oracle tokens are not a deployment candidate. Preserve raw baseline and do not retrain until causality is better localized. No V1 ZIP comparison, no listening claim, no stable promotion.

Reusable stdlib analyzer tools/audit_s1_fixed_token_ceiling.py --source result.json --output audit.json; selftest added to shared CPU checks.
