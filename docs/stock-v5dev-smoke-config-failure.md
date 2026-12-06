# Stock v5dev T4 smoke: configuration boundary

The version-1 run 47606392985 reached the single visible T4 gate, but did not start model load or synthesis. Its receipt recovered by read-only Actions run 47641594228 (job 146057019385) reports `config` / `validation_error`. Worker `327877fec3e0e3aceb52b39ab84c24f6b0b13221`; runtime `7074c439a2964c01abe8605eff19d818238015ad`.

The harness passed the pathlib.Path returned by shutil.copyfile directly into native TTS_Config, which accepts only a string path or dict. Reproduced AssertionError using the exact pinned configuration class in isolation, and confirmed that conversion to str reads the identical stock YAML at FP32. CPU tests also guard against a CPU/half/wrong-version outcome. This changes the research harness only, no model weights or inference settings. No GPU PCM, quality or timing result yet.
