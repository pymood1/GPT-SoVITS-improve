# V35: matched same-speaker prompts improved the locked discovery set

[Bounded run](https://github.com/pymood1/GPT-SoVITS-improve/actions/runs/47196956382), aggregate artifact 15772246014. Code `85c5156360c2c5048409aca8760ee8c38adca8d9`. Parent V33 manifest `c7751e2cec9105633c6429a1ba08af205d2f2adc8819402c8f51be4b8f8451e7`; exact ten matches from independent CPU preflight `77f3cf9c9c57f159660b5a7146166f43666ab4c621e143d0040b46b971b61015`. Six other V33 target speakers had no eligible same-speaker reference. Each scored arm covered the same 10 clips and 135 characters in both ASRs. No training or release change.

The target utterance's no-gain oracle semantic tokens, target phones, checkpoints and render seeds were fixed. Cross- and same-speaker references were separate recordings, chosen before outcomes with duration difference ≤0.35 s and phone-count ratio ≤1.25. References did not share target transcripts. The matched cross-speaker reference is not necessarily the one used in V33.

| Measure | Real audio | Cross-speaker conditioning | Same-speaker conditioning |
| --- | ---: | ---: | ---: |
| Whisper character errors | 8 (5.93%) | 27 (20.00%) | 16 (11.85%) |
| Whisper p90 / cases ≥50% | 25.36% / 0 | 47.63% / 1 | 28.75% / 1 |
| XLS-R character errors | 45 (33.33%) | 65 (48.15%) | 60 (44.44%) |
| XLS-R p90 / cases ≥50% | 74.29% / 4 | 82.00% / 6 | 83.75% / 4 |
| Speaker cosine to actual target | — | .57624 | .79608 |

Cross-to-same win/tie/loss: Whisper 5/3/2, XLS-R 6/1/3. Four improved in both, two worsened in both, one moved in opposite directions. Same-minus-cross integer error counts remained favorable after dropping any one target (Whisper −13 to −4, XLS-R −8 to −1). XLS-R p90 nevertheless increased 1.75 points. Speaker similarity is to the actual target voice, and an expected benefit of same-speaker conditioning, not a blinded naturalness score.

**Decision:** reasonable to replicate, not to promote. Prompt transcript, recording characteristics and speaker all vary between arms. Use fresh target utterances/speakers independent of the V33 outcome set; preflight two distinct recordings of the same normalized reference transcript across speakers to remove the textual difference. References must exclude every target transcript and training/guard text. Keep the old inventory split immutable and select any repeated-reference transcript pairs in a separate, pre-outcome step. Stop and report low coverage rather than claim confirmation from an underpowered exact-text sample. Do not relax V32 gates or synthesize 10k from this result.
