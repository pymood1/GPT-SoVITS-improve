"""V33 paired waveform generation and private scoring request."""
import hashlib
import math
import re
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

from tools.s1_v33_panel import ARMS, _encode

EVAL_SR = 16000
TARGET_RMS = 10 ** (-23 / 20)
MAX_GAIN = 32.0
CASE_ID = re.compile(r"(?:v33|v36|v37|v39)-(?:0[1-9]|1[0-6])")


def _locked_cases(panel):
    data = {k: v for k, v in panel.items() if k != "manifest_sha256"}
    if hashlib.sha256(_encode(data)).hexdigest() != panel.get("manifest_sha256"):
        raise ValueError("Panel digest mismatch")
    cases = panel["cases"]
    if (not 1 <= len(cases) <= 16 or
        any(not CASE_ID.fullmatch(c["case_id"]) for c in cases) or
        len({c["case_id"] for c in cases}) != len(cases)):
        raise ValueError("Invalid case identity")
    return cases


def _evaluation_audio(audio, sr):
    x = np.asarray(audio, dtype=np.float32)
    if x.ndim == 2 and 1 <= x.shape[1] <= 2:
        x = x.mean(axis=1)
    if (type(sr) is not int or not 8000 <= sr <= 192000 or x.ndim != 1
        or not sr // 10 <= x.size <= 30 * sr or not np.isfinite(x).all()):
        raise ValueError("Invalid evaluation waveform")
    if sr != EVAL_SR:
        g = math.gcd(sr, EVAL_SR)
        x = resample_poly(x, EVAL_SR // g, sr // g)
    rms = float(np.sqrt(np.mean(x.astype(np.float64) ** 2)))
    if not np.isfinite(x).all() or rms < 1e-8:
        raise ValueError("Invalid or silent evaluation waveform")
    gain = min(TARGET_RMS / rms, MAX_GAIN, .95 / float(np.abs(x).max()))
    return np.asarray(x * gain, dtype=np.float32), gain


def materialize(panel, load_raw, render_pair, output, *, arms=ARMS):
    """Score all arms with identical mono/resample/gain policy; never skip a case."""
    cases = _locked_cases(panel)
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False, mode=0o700)
    request = dict(language="ko", texts=[], references=[], samples=[])
    metrics = []
    for idx, case in enumerate(cases, 1):
        cid = case["case_id"]
        raw, raw_sr = load_raw(case["target"])
        prepared_raw = _evaluation_audio(raw, raw_sr)
        synth = render_pair(case)
        if set(synth) != set(arms[1:]):
            raise ValueError("Unexpected render arms")
        request["texts"].append(case["target"]["text"])
        for arm in arms:
            if arm == "raw":
                wave, gain = prepared_raw
                source_sr = raw_sr
            else:
                data, source_sr = synth[arm]
                wave, gain = _evaluation_audio(data, source_sr)
            path = str(output / f"{cid}-{arm}.wav")
            wavfile.write(path, EVAL_SR, wave)
            # SV compares renders to real target identity. Raw vs itself is a sanity check only.
            if arm == "raw":
                request["references"].append(path)
            request["samples"].append(dict(label=arm, reference_index=idx, text_index=idx, path=path))
            metrics.append(dict(case_id=cid, arm=arm, input_sr=source_sr,
                                eval_seconds=wave.size / EVAL_SR, gain=gain))
    return request, metrics


def scoring_rows(panel, scores, *, arms=ARMS):
    """Join existing scorer identities to the locked panel; strip private fields."""
    cases = _locked_cases(panel)
    rows = []
    for score in scores:
        i = score.get("text_index")
        ref = score.get("reference_index")
        if (type(i) is not int or not 1 <= i <= len(cases) or type(ref) is not int
            or ref != i or score.get("label") not in arms):
            raise ValueError("Invalid scorer identity")
        rows.append(dict(case_id=cases[i - 1]["case_id"], arm=score["label"],
                         char_errors=score["char_errors"], char_count=score["char_count"]))
    return rows


def render_v5_pair(engine, model, frontend, case, *, gain_audit=None):
    """Render differing semantic tokens with the same V27 frontend and v5 settings."""
    import torch
    from TTS_infer_pack.TTS import load_audio_gpu
    from tools.s1_native_stop_trace import generate
    from tools.s1_s2_cfm_midpoint import research_v5

    device = engine.configs.device
    with torch.inference_mode():
        ref, rx, rb = frontend(case["prompt"])
        target, tx, tb = frontend(case["target"])
        if rx.shape[-1] != case["prompt"]["phone_count"] or tx.shape[-1] != case["target"]["phone_count"]:
            raise ValueError("Locked frontend phone count changed")
        engine.set_ref_audio(str(ref))
        prompt = engine.prompt_cache["prompt_semantic"].reshape(1, -1).long().clone()
        if gain_audit is None:
            inputs = torch.cat((rx, tx), 1)
            bert = torch.cat((rb, tb), 2)
            torch.manual_seed(case["s1_seed"])
            generated, _, _ = generate(model, inputs, torch.tensor([inputs.size(1)], device=device),
                                        prompt, bert)
            native = generated[:, prompt.size(1):].reshape(1, 1, -1).long()
        audio, _ = load_audio_gpu(str(target), 16000, device, mono=True, dtype=torch.float32,
                                  match_librosa=True)

        def extract(wave):
            h = engine.cnhuhbert_model.model(wave.reshape(1, -1))["last_hidden_state"].transpose(1, 2)
            return engine.vits_model.extract_latent(h)[0, 0].reshape(1, 1, -1).long()

        oracle = extract(audio)
        if gain_audit is None:
            comparison = ("native", native)
        else:
            from tools.s1_v34_gain import training_style_gain
            peak = audio.abs().amax().item()
            gain = training_style_gain(peak)
            variant = extract(audio * gain)
            if oracle.shape != variant.shape:
                raise ValueError("Gain unexpectedly changed token frame count")
            gain_audit.append(dict(case_id=case["case_id"], input_peak=peak, gain=gain,
                                   token_frames=oracle.numel(), agreement=(oracle == variant).float().mean().item()))
            comparison = ("oracle_gain", variant)
        result = {}
        for arm, ids in (("oracle", oracle), comparison):
            if not ids.numel() or ids.min().item() < 0 or ids.max().item() >= 1024:
                raise ValueError("Invalid semantic tokens")
            engine.set_ref_audio(str(ref))
            engine.prompt_cache["prompt_semantic"] = prompt.flatten().clone()
            engine.prompt_cache["phones"] = rx[0].tolist()
            cfm = engine.vits_model.cfm
            original = cfm.inference

            def inference(*args, **kwargs):
                return research_v5(cfm, *args, **kwargs, method="euler",
                                   guidance_interval=(0., 1.), noise_override=.875, diagnostics={})

            try:
                cfm.inference = inference
                torch.manual_seed(case["render_seed"])
                audio = engine.using_vocoder_synthesis(ids, tx, sample_steps=32, cfg_rate=1.3)
            finally:
                cfm.inference = original
            sr = int(engine.vocoder_configs["sr"])
            if sr != 48000:
                raise ValueError("Unexpected v5 vocoder sample rate")
            result[arm] = (audio.detach().float().cpu().numpy().reshape(-1), sr)
        return result
