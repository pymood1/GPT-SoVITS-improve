# V40 same-origin pair guard

The pause-floor meter assumes the same sample index represents the same moment in both signals. Same text, reference, or duration does not establish that. V39's retained artifact (15811074918) is results only, not matched waveforms; the available review clips are distinct renders and cannot be used as pairs.

## Valid use

Use the same decoded waveform before/after an isolated deterministic operation, or known byte-calibrated replays from the exact same source. A caller can supply a known integer sample offset (max 250 ms); do not fit an offset from the scored audio, trim a labeled window, or use this function as forced alignment for two synthesis runs. Provenance and bandwidth still require separate checks. The guard checks fixed 100 ms active tiles in 120–3500 Hz before returning paired deltas. Thresholds (min .70, median .92) are operational controls, not universal speech or perceptual thresholds; reject ambiguous pairs without ranking.

Seven CPU tests passed across the floor, replay and pair modules. Independent replay on the pinned VCTK clip p227_271_mic1, 30 active tiles: no-op, a declared 587-sample delay and 6.2 kHz lowpass passed (worst and median correlation rounded to 1.0000); the undeclared 745-sample delay and equal-length late splice both failed. Lowpass passing alignment explicitly does not imply unchanged audio quality. One real control cannot estimate false-accept or false-reject rates.

## Localize before proposing treatment

`TTS.audio_postprocess` appends exact zeros after each fragment when the interval is positive; optional super-sampling runs after concatenation. A window containing appended zeros can hide earlier residual sound, and a window taken after changing interval can suddenly contain speech. Separate scheduled padding, generated pre-padding tails between words/phrases, and active speech. For native v5dev with super-sampling off, score S2 waveform against native postprocessing on the *same fragment*, preserving native timing and explicitly excluding generated padding from its speech and natural pause metrics; treat padded windows as a distinct exact-zero control, not a high-quality noise measurement. If these stages differ only by gain and PCM quantization, do not attribute the residual to padding. Retain only aggregate diagnostics and evidence limits. No training or production change.
