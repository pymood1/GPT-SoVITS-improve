"""One matched native export boundary per case; aggregate-only result."""
from inspect import signature

import numpy as np

from tools.s1_v40_floor import SR
from tools.s1_v41_stage import inspect_fragment

LIMIT = 4
ZONES = ("generated_edge_before_pcm", "generated_edge_after_pcm", "known_padding")
FEATURES = ("floor_p90_drel", "floor_hf_p90_drel")


def observe(engine, render):
    """Only use on an isolated, sequential TTS instance, restoring its method."""
    native = engine.audio_postprocess
    binding = signature(native)
    override = vars(engine).get("audio_postprocess")
    had_override = "audio_postprocess" in vars(engine)
    seen = []

    def tap(*args, **kwargs):
        if seen:
            raise ValueError("Expected one native export call")
        call = binding.bind(*args, **kwargs)
        call.apply_defaults()
        p = call.arguments
        chunks = p["audio"]
        sr = p["sr"]
        if (sr != SR or p["super_sampling"] or p["split_bucket"]
                or p["fragment_interval"] != .3 or len(chunks) != 1 or len(chunks[0]) != 1):
            raise ValueError("Unexpected native single-fragment export mode")
        fragment = chunks[0][0]
        source = fragment.detach().clone()
        peak = source.abs().max()
        scaled = bool(peak > 1)
        if scaled:
            source /= peak
        raw = source.float().cpu().numpy().copy()
        unpadded_sr, unpadded = native([[fragment.detach().clone()]], sr,
                                       split_bucket=False, fragment_interval=0.,
                                       super_sampling=False)
        padded_sr, padded = native(*args, **kwargs)
        if unpadded_sr != sr or padded_sr != sr:
            raise ValueError("Unexpected sample rate change during export")
        data = inspect_fragment(raw, unpadded, padded, pad_samples=int(.3*sr), sr=sr)
        data["native_peak_scaling"] = scaled
        seen.append((np.asarray(padded).copy(), data))
        return padded_sr, padded

    engine.audio_postprocess = tap
    try:
        sr, wav = render()
    finally:
        if had_override:
            engine.audio_postprocess = override
        else:
            del engine.audio_postprocess
    if (len(seen) != 1 or sr != SR or np.asarray(wav).dtype != np.int16
            or not np.array_equal(wav, seen[0][0])):
        raise ValueError("Native TTS output differs from observed export")
    return seen[0][1]


def aggregate(reports):
    if len(reports) != LIMIT or not all(x["native_prefix_equal"] is True for x in reports):
        raise ValueError("Incomplete exact-boundary capture")
    def limits(xs):
        xs = tuple(xs)
        if not all(np.isfinite(x) for x in xs):
            raise ValueError("Nonfinite stage result")
        return [float(min(xs)), float(max(xs))]
    return {
        "actual_cases": LIMIT,
        "native_prefix_matches": LIMIT,
        "peak_scaled_cases": sum(x["native_peak_scaling"] for x in reports),
        "max_pcm_error_lsb": max(x["max_pcm_error_lsb"] for x in reports),
        "edge_levels_db": {z: {m: limits(x[z][m] for x in reports) for m in FEATURES} for z in ZONES},
        "edge_after_minus_before_db": {m: limits(x[ZONES[1]][m] - x[ZONES[0]][m]
                                                 for x in reports) for m in FEATURES},
        "pad_exact_zero_samples_min": min(x[ZONES[2]]["exact_zero_samples"] for x in reports),
        "production_approved": False,
    }
