"""Controlled native v5 reference-mel probe; keep S1 and other S2 inputs fixed."""
import numpy as np

from tools.s1_v38_boundary import TorchOps, _observe, _swap_method
from tools.s1_v43_reference_tag import TAGS, diagonal_control, tagged_reference


def _swap_raw(engine, mode, prefixes, *, apply_tag=None):
    def replace(original):
        def synth(*args, **kwargs):
            cache = engine.prompt_cache
            raw = cache["raw_audio"]
            sr = cache["raw_sr"]
            if engine.configs.version != "v5dev" or raw.ndim != 2 or raw.shape[0] != 1:
                raise ValueError("Expected the mono v5dev reference-mel path")
            changed = raw.detach().clone()
            base = raw[0].detach().float().cpu().numpy().copy()
            if mode in TAGS or apply_tag is not None:
                payload = changed[0].float().cpu().numpy()
                tagged = (tagged_reference(payload, int(sr), mode) if apply_tag is None
                          else apply_tag(payload, int(sr), mode))
                changed[0].copy_(changed.new_tensor(tagged))
            if mode in prefixes:
                raise ValueError("Duplicate raw conditioning tag call")
            prefixes[mode] = (int(sr), changed[0].detach().float().cpu().numpy().copy())
            if "clean" in prefixes:
                if (prefixes["clean"][0] != int(sr) or not np.array_equal(prefixes["clean"][1],base)):
                    raise ValueError("Conditioning reference drifted across tag arms")
            else:
                prefixes["clean"] = (int(sr), base)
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
    prefixes = {}
    for mode in ("clone",*TAGS):
        with _swap_raw(engine, mode, prefixes):
            _, out = _observe(engine, render, "base", ops, expected=cap, noise_seed=noise_seed)
        if mode=="clone":
            if out[1] != baseline[1] or not np.array_equal(out[0],baseline[0]):
                raise ValueError("Reference swap no-op did not preserve native output")
        else:
            outs[mode]=_without_padding(out)
    return {"output":diagonal_control(outs,48000),
            "input":diagonal_control({k:prefixes[k][1] for k in ("clean",*TAGS)},prefixes["clean"][0])}


def panel_summary(reports):
    if len(reports)!=4:
        raise ValueError("Need exactly four predeclared completed cases")
    columns=("own_vs_clean","own_vs_wrong","wrong_vs_clean")
    def passed(row):
        return all(row[f][k]>=3.0 for f in TAGS for k in columns[:2])
    out={"actual_cases":4,"exact_sham_cases":4,"production_approved":False}
    for side in ("input","output"):
        xs=[x[side] for x in reports]
        n=sum(passed(x) for x in xs)
        def bounds(f,k):
            values=[row[f][k] for row in xs]
            if not all(np.isfinite(v) for v in values):
                raise ValueError("Nonfinite tag contrast")
            return [float(min(values)),float(max(values))]
        out[side]={"joint_positive_cases":n,
                   "contrast_ranges_db":{f:{k:bounds(f,k) for k in columns} for f in TAGS}}
    out["supports_specific_path_transfer"]=out["output"]["joint_positive_cases"]>=3
    return out
