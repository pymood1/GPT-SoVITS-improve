"""Render target semantics with fixed V33 oracle extraction and two reference clips."""
from pathlib import Path


def fixed_target_pairs(case, frontend, extract, render):
    target, tx, _ = frontend(case["target"])
    cross = frontend(case["cross_prompt"])
    same = frontend(case["same_prompt"])
    if len({Path(p).resolve() for p in (target, same[0], cross[0])}) != 3:
        raise ValueError("Target and references must be distinct recordings")
    ids = extract(target)
    seed = case["render_seed"]
    return {"oracle": render(cross, ids, tx, seed),
            "oracle_same_speaker": render(same, ids, tx, seed)}


def render_v5_same_cross(engine, frontend, case):
    import torch
    from TTS_infer_pack.TTS import load_audio_gpu
    from tools.s1_s2_cfm_midpoint import research_v5

    def checked_front(row):
        value = frontend(row)
        if value[1].shape[-1] != row["phone_count"]:
            raise ValueError("Locked frontend phone count changed")
        return value

    def extract(path):
        audio, _ = load_audio_gpu(str(path), 16000, engine.configs.device,
                                  mono=True, dtype=torch.float32, match_librosa=True)
        h = engine.cnhuhbert_model.model(audio.reshape(1, -1))["last_hidden_state"].transpose(1, 2)
        ids = engine.vits_model.extract_latent(h)[0, 0].reshape(1, 1, -1).long()
        if not ids.numel() or ids.min().item() < 0 or ids.max().item() >= 1024:
            raise ValueError("Invalid semantic tokens")
        return ids

    def render(ref, ids, tx, seed):
        path, phones, _ = ref
        engine.set_ref_audio(str(path))
        prompt = engine.prompt_cache["prompt_semantic"].reshape(-1).long().clone()
        engine.prompt_cache["prompt_semantic"] = prompt
        engine.prompt_cache["phones"] = phones[0].tolist()
        cfm = engine.vits_model.cfm
        original = cfm.inference

        def inference(*args, **kwargs):
            return research_v5(cfm, *args, **kwargs, method="euler",
                               guidance_interval=(0., 1.), noise_override=.875, diagnostics={})

        try:
            cfm.inference = inference
            torch.manual_seed(seed)
            audio = engine.using_vocoder_synthesis(ids.clone(), tx, sample_steps=32, cfg_rate=1.3)
        finally:
            cfm.inference = original
        sr = int(engine.vocoder_configs["sr"])
        if sr != 48000:
            raise ValueError("Unexpected v5 vocoder sample rate")
        return audio.detach().float().cpu().numpy().reshape(-1), sr

    with torch.inference_mode():
        return fixed_target_pairs(case, checked_front, extract, render)
