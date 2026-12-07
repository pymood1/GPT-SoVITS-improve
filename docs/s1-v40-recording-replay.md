# V40: paired perturbations on recorded speech and existing renders

This is a CPU-only check of the meter, not validation of a denoiser or an estimate of listening quality.

## Method

- Recorded control: seven English 48 kHz mono PCM16 VCTK 0.92 mic1 clips from three adult speakers. Original corpus: Yamagishi, Veaux, MacDonald (2019), [Edinburgh DataShare](https://doi.org/10.7488/ds/2645), CC BY 4.0. The release was downsampled from 96 kHz recordings, not upsampled from telephone bandwidth. Retrieved through the FLAC [mirror](https://huggingface.co/datasets/kth-tmh/vctk), revision `bf27f6ca7ad62afe2212b7094ef1f198a81d8b66`, train rows 30, 32, 34, 820, 826, 830 and 1696. Confirmed stream format and decoded losslessly with ffmpeg to PCM16 WAV, without resampling. No audio redistributed.
- Four existing Korean model renders in 48 kHz PCM containers, checked locally only. Container rate is not proof of original effective bandwidth. Different texts/references are not paired runs; no ranking across these files, and no private audio or timing metadata in this branch.
- Markers came from a conservative 50 ms RMS scan of unchanged audio, excluding ambiguous transitions from the scored masks; they are approximate high/low-energy windows, not human-audited silence labels. Dropouts of 170–190 ms were chosen wholly within active spans before applying any variants. Same sample indices across the within-take controls; no alignment of unrelated takes. Same coherent noise draw per take tested at 48/42/36 dB relative to masked active RMS; also apply gain ×0.31, an aggressive 6.2 kHz lowpass and exact short muting.
- Reproduce public controls from this checkout after verifying the compressed bytes below and locally decoding them: `python tools/s1_v40_replay.py docs/s1-v40-vctk-pair-spec.json` (run from a directory containing the decoded WAVs, or make the path entries absolute). No GPU. Run the unit guard with `PYTHONPATH=tools python -m unittest discover -s tests -p 'test_s1_v40_replay.py'`.

## Paired effect ranges

| Control | 7 VCTK recordings | 4 existing model renders |
|---|---:|---:|
| 48 dB injected hiss: 8–16 kHz pause-floor change | +3.16 to +15.96 dB | +6.96 to +9.73 dB |
| 48 dB injected hiss: broadband pause-floor change | +0.02 to +0.12 dB | +0.01 to +0.05 dB |
| 42 / 36 dB injected hiss: 8–16 kHz pause-floor change | +8.36 to +21.80 / +14.02 to +27.75 dB | +12.29 to +15.58 / +18.13 to +21.51 dB |
| 6.2 kHz lowpass: active high-band share change | −68.02 to −61.23 dB | −67.42 to −65.54 dB |
| 6.2 kHz lowpass: broadband pause-floor change | −0.02 to +0.15 dB | −0.18 to 0.00 dB |
| Muting: additional low-energy active frames | +3.19 to +9.23 pp | +3.08 to +4.91 pp |

Gain-only delta was numerical zero. Lowpass also lowered the high-band pause floor strongly, so this number alone would falsely reward filtering out speech detail. It additionally increased the low-energy-frame rate by as much as 6.4 points in the VCTK panel; the dropout number is not uniquely specific to muting. Muting changed the normalized broadband floor by up to +2.44 dB because it affected the shared speech anchor; treat small paired differences accordingly. Noise levels here are injected active-RMS-relative values, not audible thresholds.

## Next decision

Keep broadband floor, high-band floor, active bandwidth and dropout separate. Do not optimize any one of them. First reconstruct a genuinely same-text, same-reference model pair for the previously noted issue (or use identical-output no-op and known artifact controls when an original pair cannot be recovered). Lock independent active/quiet masks and compare without timing leakage; classify changes as hypotheses pending listening, ASR and voice checks. No production change, no model-quality conclusion.

```text
710247e1a38392be80eb477eccdad72b56bd0fca31d0b4be8df1dcbfbeb43d38  p225_017_mic1.flac
85b01dde78e700c9441c4e92301da9a281886c53e18452fa3fee0695a9c5c834  p225_018_mic1.flac
663b21c1c0c920c0648c16e5fc23c7e024c5e0e93d5aa83aab7e3021beedc3a7  p225_019_mic1.flac
f9c8b4dbc48c90d94c7fff530ff56d0838b03144707505a5dd0027ceef4c3b41  p226_188_mic1.flac
bc2cc3fbbf6a57e26429e8a9aa14734dcca0f4b325236c955a3b670d51049414  p226_191_mic1.flac
9199e37fe286426203868d411f39bcd3da97920644cdeb4aaf24c07cf4eadc16  p226_193_mic1.flac
4007957db8d2dd51a8119c3f7b3d7dbac1138f797880e76038501d8be6f414cb  p227_271_mic1.flac
```
