"""V33 Kaggle renderer: reuse the pinned V32 partition, then score held-out audio."""
import argparse
import json
import subprocess
import tempfile
from pathlib import Path

EXPECTED = (260, 40, 70, 65, 97, 17, 25, 22)


def validate_inventory(meta):
    got = tuple(z for name in ("calibration", "audit")
                for z in (meta[name]["rows"], meta[name]["speakers"],
                          meta[name]["bins"]["3-8"], meta[name]["bins"]["9-12"]))
    if not meta["metadata_floor_met"] or got != EXPECTED:
        raise ValueError("Pinned CV22 selection drift")


def eligible_prompts(rows):
    ids = {r["id"] for r in rows if 3.2 <= r["seconds"] <= 4.5}
    if not ids:
        raise ValueError("No calibration prompt within reference duration bounds")
    return ids


def decode_source(data, path):
    from scipy.io import wavfile
    from tools.s1_cv22_audio_preflight import ffmpeg_exe
    proc = subprocess.run([ffmpeg_exe(), "-v", "error", "-i", "pipe:0",
                           "-c:a", "pcm_f32le", str(path)], input=data,
                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=30)
    if proc.returncode:
        raise ValueError("Source decode failed")
    sr, pcm = wavfile.read(path)
    return pcm, int(sr)


def inventory(meta):
    from huggingface_hub import hf_hub_download
    from tools.s1_cv22_short_real_inventory import (
        REPO, REVISION, blocked_from_private, norm, parse_durations, parse_tsv, select)
    def fetch(name):
        return hf_hub_download(REPO, "transcript/ko/" + name, repo_type="dataset", revision=REVISION)
    durations = parse_durations(fetch("clip_durations.tsv"))
    rows = [row for split in ("train", "dev", "test")
            for row in parse_tsv(fetch(split + ".tsv"), split, durations)]
    summary, cal, aud = select(rows, blocked_from_private(meta))
    validate_inventory(summary)
    for key in ("speaker_id", "text"):
        canon = norm if key == "text" else str
        if {canon(x[key]) for x in cal} & {canon(x[key]) for x in aud}:
            raise ValueError("Calibration and audit overlap")
    return cal, aud


def main(meta, output, revision, *, gain_study=False, prompt_study=False):
    if gain_study and prompt_study:
        raise ValueError("Studies must vary only one factor")
    import torch
    from TTS_infer_pack.TTS import TTS, TTS_Config
    from tools.evaluate_s1_next_waveforms import features
    from tools.s1_cv22_audio_preflight import download
    from tools.s1_v33_panel import ARMS, freeze_panel
    from tools.s1_v34_gain import GAIN_ARMS, confirm_panel
    from tools.s1_v33_waveforms import materialize, render_v5_pair
    from tools.s1_synthetic_mixed_v30 import assets_for
    from tools.s1_waveform_frontend import ensure_worker_nltk

    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    cal, aud = inventory(meta)
    prompts = eligible_prompts(cal)
    cal = [r for r in cal if r["id"] in prompts]
    audio = download(cal + aud)
    paths = {}
    durations = {}
    for ix, row in enumerate(cal):
        path = output / f"prompt-{ix:03}.wav"
        pcm, sr = decode_source(audio[row["clip"]], path)
        if 3.05 <= len(pcm) / sr <= 4.85:
            paths[row["id"]] = path
            durations[row["id"]] = len(pcm) / sr
    cal = [row for row in cal if row["id"] in paths]
    if not cal:
        raise ValueError("No decoded prompts satisfy bounds")
    if prompt_study:
        for row in aud:
            path = output / f"audit-{len(paths):03}.wav"
            pcm, sr = decode_source(audio[row["clip"]], path)
            paths[row["id"]] = path
            durations[row["id"]] = len(pcm) / sr

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    with tempfile.TemporaryDirectory() as tmp:
        cfg = TTS_Config({"custom": dict(TTS_Config.default_configs["v5dev"],
                                         device="cuda:0", is_half=False)})
        cfg.configs_path = str(Path(tmp) / "tts.yaml")
        e = TTS(cfg)
        ensure_worker_nltk()
        assets_for(e, revision)
        e.text_preprocessor.multilingual_bert = None
        if e.precision != torch.float32:
            raise ValueError("FP32 engine required")
        model = e.t2s_model.model.eval().requires_grad_(False)
        cached = {}
        cols = {}
        with torch.inference_mode():
            for row in cal + aud:
                x, bert = features(e, row["text"], language="all_ko")
                if torch.count_nonzero(bert).item():
                    raise ValueError("Korean frontend BERT contract changed")
                cached[row["id"]] = x, bert
                cols[row["id"]] = dict(row, phone_count=int(x.shape[-1]))
                if prompt_study:
                    cols[row["id"]]["decoded_seconds"] = durations[row["id"]]
        cal_features = [cols[r["id"]] for r in cal]
        aud_features = [cols[r["id"]] for r in aud]
        gain_audit = [] if gain_study else None
        if prompt_study:
            from tools.s1_v35_panel import ARMS as prompt_arms, freeze_prompt_panel
            from tools.s1_v35_renderer import render_v5_same_cross
            panel = freeze_prompt_panel(cal_features, aud_features)
            arms = prompt_arms
        else:
            panel = freeze_panel(cal_features, aud_features)
            if len(panel["cases"]) != 16:
                raise ValueError("Panel did not reach 16 distinct audit speakers")
            if gain_study:
                confirm_panel(panel)
            arms = GAIN_ARMS if gain_study else ARMS
        by_id = {r["id"]: r for r in aud}
        def load_raw(target):
            row_id = target["id"]
            if prompt_study:
                from scipy.io import wavfile
                sr, pcm = wavfile.read(paths[row_id])
                return pcm, int(sr)
            path = output / f"target-{len(paths):03}.wav"
            paths[row_id] = path
            return decode_source(audio[by_id[row_id]["clip"]], path)
        def frontend(row):
            return paths[row["id"]], *cached[row["id"]]
        def render(case):
            if prompt_study:
                return render_v5_same_cross(e, frontend, case)
            return render_v5_pair(e, model, frontend, case, gain_audit=gain_audit)
        request, metrics = materialize(panel, load_raw, render, output / "wav", arms=arms)
    (output / "private-result.json").write_text(json.dumps(
        dict(panel=panel, request=request, waveforms=metrics, gain_audit=gain_audit), ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("meta", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("revision")
    study = p.add_mutually_exclusive_group()
    study.add_argument("--gain-study", action="store_true")
    study.add_argument("--prompt-study", action="store_true")
    a = p.parse_args()
    main(a.meta, a.output, a.revision, gain_study=a.gain_study, prompt_study=a.prompt_study)
