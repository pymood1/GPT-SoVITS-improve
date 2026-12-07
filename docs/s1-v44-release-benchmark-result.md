# Stock v5dev vs. released V1: matched 10-seed result

**Decision:** V1 is a usable alternative, not a proven across-the-board upgrade. Keep it available, but don't make it the default over stock based on this panel. The two ASRs disagree on aggregate CER, and V1 had slightly lower speaker similarity and slightly slower warm generation.

[Verified run](https://github.com/pymood1/GPT-SoVITS-improve/actions/runs/47358808413) · [Aggregate JSON](s1-v44-release-benchmark-result.json) · [Method](s1-v44-release-benchmark-method.md)

The exact release package was checked against its own manifest and pinned runtime. Stock and V1 differ only in S2 weights, with shared S1, vocoder, same FP32 runtime and inference options. Four locked Korean reference/target pairs, ten matching seeds per pair, 40 pairs/80 generated clips on T4. Not 40 independent speakers. CER means character error rate (lower is better); the recognizers are noisy, as shown by the raw target controls.

| Metric | Stock v5dev | V1 |
|---|---:|---:|
| Whisper CER | 12.79% (55/430) | 13.26% (57/430) |
| XLS-R CER | 42.09% (181/430) | 39.77% (171/430) |
| Worst per-seed Whisper p90 CER | 44.00% | 44.00% |
| Worst per-seed XLS-R p90 CER | 82.33% | 88.00% |
| Whisper runs flagged severe | 2/40 | 1/40 |
| XLS-R runs flagged severe | 23/40 | 17/40 |
| Mean speaker cosine (higher is better) | 0.641 | 0.629 |
| T4 warm render seconds (p50 / p90) | 7.57 / 10.36 | 7.86 / 10.51 |
| T4 render seconds per generated second (p50 / p90) | 3.92 / 5.74 | 4.05 / 5.93 |
| Clip fraction (p50 / p90) | 0 / 0 | 0 / 0 |
| Final 200 ms high-frequency proxy (median / p90, dB) | −43.55 / −37.24 | −45.73 / −37.75 |

Raw target CER: Whisper 13.95%, XLS-R 37.21%. The final 200 ms proxy includes possible speech and does not establish noise reduction, clarity, or naturalness. No listener MOS or desktop timings. Lower severe counts for V1 did not imply a better worse-case per-seed tail. Repeated seeds on the same input cannot support broad significance claims.

| Seed | Whisper stock → V1 | XLS-R stock → V1 | Whisper V1 wins / ties / losses | XLS-R V1 wins / ties / losses |
|---:|---:|---:|---:|---:|
| 2027 | 11.63% → 11.63% | 32.56% → 34.88% | 0 / 4 / 0 | 1 / 1 / 2 |
| 5003 | 13.95% → 11.63% | 41.86% → 37.21% | 1 / 3 / 0 | 2 / 1 / 1 |
| 8699 | 16.28% → 16.28% | 51.16% → 53.49% | 0 / 4 / 0 | 1 / 2 / 1 |
| 13997 | 11.63% → 13.95% | 53.49% → 44.19% | 1 / 2 / 1 | 3 / 0 / 1 |
| 18313 | 11.63% → 9.30% | 32.56% → 39.53% | 1 / 3 / 0 | 1 / 1 / 2 |
| 22531 | 11.63% → 11.63% | 37.21% → 34.88% | 1 / 2 / 1 | 3 / 0 / 1 |
| 27409 | 11.63% → 16.28% | 51.16% → 37.21% | 0 / 3 / 1 | 3 / 1 / 0 |
| 31793 | 9.30% → 13.95% | 34.88% → 37.21% | 0 / 2 / 2 | 2 / 0 / 2 |
| 40709 | 13.95% → 13.95% | 37.21% → 44.19% | 0 / 4 / 0 | 1 / 1 / 2 |
| 60497 | 16.28% → 13.95% | 48.84% → 34.88% | 1 / 2 / 1 | 3 / 1 / 0 |
| All 40 pairs | 12.79% → 13.26% | 42.09% → 39.77% | 5 / 29 / 6 | 20 / 8 / 12 |

At the level of CER pooled within each seed (four cases per seed), V1 wins/ties/losses are 3/4/3 for Whisper and 5/0/5 for XLS-R.
