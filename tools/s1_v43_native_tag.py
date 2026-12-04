"""Controlled native v5 reference-mel probe; keep S1 and other S2 inputs fixed."""
import numpy as np

from tools.s1_v38_boundary import TorchOps, _observe, _swap_method
from tools.s1_v43_reference_tag import TAGS, diagonal_control, tagged_reference


def _swap_raw(engine, mode):
    def replace(original):
        def synth(*args, **kwargs):
            cache = engine.prompt_cache
            raw = cache["raw_audio"]
            sr = cache["raw_sr"]
            if engine.configs.version != "v5dev" or raw.ndim != 2 or raw.shape[0] != 1:
                raise ValueError("Expected the mono v5dev reference-mel path")
            changed = raw.detach().clone()
            if mode in TAGS:
                payload = changed[0].float().cpu().numpy()
                tagged = tagged_reference(payload, int(sr), mode)
                changed[0].copy_(changed.new_tensor(tagged))
            cache["raw_audio"] = changed
            try:
                return original(*args, **kwargs)
            finally:
                cache["raw_audio"] = raw
        return synth
    return _swap_method(engine, replace)


def _without_padding(out):
    pcm, sr = out
    x=np.asarray(pcm)
    pad=round(.3*sr)
    if (sr != 48000 or x.dtype != np.int16 or x.ndim != 1 or x.size < sr + pad
            or np.any(x[-pad:] != 0)):
        raise ValueError("Unexpected native output or nonzero padding")
    return x[:-pad].astype(np.float64)/32768.


def probe(engine, render, *, render_seed, ops=None):
    """One existing reference, same target and native RNG, two isolated tag arms."""
    if type(render_seed) is not int or not 0 <= render_seed < 2**32:
        raise ValueError("Unpinned seed")
    ops = TorchOps() if ops is None else ops
    noise_seed = (0x291938 + render_seed) % (2**32)
    cap, baseline = _observe(engine, render, "base", ops, noise_seed=noise_seed)
    outs = {"clean":_without_padding(baseline)}
    for mode in ("clone",*TAGS):
        with _swap_raw(engine, mode):
            _, out = _observe(engine, render, "base", ops, expected=cap, noise_seed=noise_seed)
        if mode=="clone":
            if out[1] != baseline[1] or not np.array_equal(out[0],baseline[0]):
                raise ValueError("Reference swap no-op did not preserve native output")
        else:
            outs[mode]=_without_padding(out)
    return diagonal_control(outs,48000)
