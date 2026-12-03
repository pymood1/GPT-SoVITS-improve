# V32 paired ASR failure analysis (2026-12-03)

The [CPU-only recovery](https://github.com/pymood1/GPT-SoVITS-improve/actions/runs/47060438171) downloaded saved score rows from [V32](https://github.com/pymood1/GPT-SoVITS-improve/actions/runs/46918187088) and exported only an aggregate. The GPU pilot job was skipped. Pairing used (reference index, text index), checked uniqueness and completeness, and reproduced the original aggregates. All 64 reference character counts agreed between recognizers. Agreement here is about the `CER >= 0.50` flag, not word-for-word agreement or human audibility.

| Among 64 retained examples | Count |
| --- | ---: |
| Both recognizers flagged | 7 |
| Whisper only | 0 |
| XLS-R only | 20 |
| Neither | 37 |

Whisper CER was 16.25%; XLS-R CER was 47.83%. All seven Whisper flags were corroborated, so the waveform failure is not merely an artifact of relying on Whisper alone. The 20 XLS-R-only flags are uncertain, not automatically actual errors or false positives. Equal reference denominators do not establish equal text normalization or eliminate shared ASR bias. The original V32 training block stands; no 10k expansion or threshold change.

[V27 retrospective replay](https://github.com/pymood1/GPT-SoVITS-improve/actions/runs/46353924248) used the same checkpoint hashes. In eight selected prior failures, replacing generated S1 tokens with real target tokens improved five, worsened two, and tied one; pooled CER moved from 26.32% to 12.28%. In eight selected controls, four tied and four worsened. This is evidence of upstream involvement, not a V32 localization result and not proof that S2 is at fault in the remaining cases.

Next discriminating comparison: use held-out Korean real recordings as raw-ASR controls, then render real-target tokens versus native S1 tokens for the same text with the same reference, S2, vocoder, and decode settings. Use both ASRs, speaker similarity and failure-tail metrics, report individual paired changes, and do not claim human preference. Keep retrospective V32 flags separate from prospective held-out results. If real-token rendering and raw speech diverge, further isolate rendering from text/ASR effects before changing the training dataset.
