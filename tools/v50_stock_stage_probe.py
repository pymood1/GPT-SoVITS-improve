"""Research-only stage sampler for one stock, warm, serial v5dev utterance.

CUDA event intervals are current-stream elapsed time, including possible idle
time. They are not summed kernel time. Host intervals include launch/stall
cost; host and CUDA intervals overlap and must not be added together.
"""
from contextlib import ExitStack
from functools import wraps
import math
from time import perf_counter
from unittest.mock import patch

EXPECTED = {
    "text_frontend": 1, "s1_semantic": 1, "s2_conditioning": 2, "reference_mel": 1,
    "s2_diffusion": 1, "vocoder": 1, "pcm_postprocess": 1,
}


def native_targets(engine, tts_module):
    return {
        "text_frontend": (engine.text_preprocessor, "preprocess"),
        "s1_semantic": (engine.t2s_model.model, "infer_panel_naive_batched"),
        "s2_conditioning": (engine.vits_model, "decode_encp"),
        "reference_mel": (engine, "_reference_mel"),
        "s2_diffusion": (tts_module, "synthesize_v5_mel"),
        "vocoder": (engine.vocoder, "forward"),
        "pcm_postprocess": (engine, "audio_postprocess"),
    }


def trace_stock(engine, tts_module, render, *, cuda, device, clock=perf_counter):
    # TTS.run assigns infer_panel to the currently resolved serial method.
    # Restore that indirect alias too, otherwise it can retain our wrapper.
    model = engine.t2s_model.model
    with patch.object(model, "infer_panel", getattr(model, "infer_panel", None), create=True):
        return trace_one(render, native_targets(engine, tts_module),
                         cuda=cuda, device=device, clock=clock)


def trace_one(render, targets, *, cuda, device, clock=perf_counter):
    """Collect only timings/counts; return the ordinary result to the caller.

    Single request/worker, with no other use of the patched engine or module.
    No mid-request synchronize; fail closed on unexpected control flow/stream.
    """
    if set(targets) != set(EXPECTED):
        raise ValueError("Exact expected stage labels required")
    stream = cuda.current_stream(device)
    def event():
        return cuda.Event(enable_timing=True)

    records = {key: [] for key in EXPECTED}
    active = False

    def instrument(original, label):
        @wraps(original)
        def wrapped(*a, **kw):
            nonlocal active
            if active or cuda.current_stream(device) != stream:
                raise ValueError("Unexpected nested stage or CUDA stream")
            first, end = event(), event()
            first.record(stream)
            start = clock()
            active = True
            try:
                out = original(*a, **kw)
            finally:
                active = False
            elapsed = (clock() - start) * 1000.0
            if cuda.current_stream(device) != stream:
                raise ValueError("Stage changed the current CUDA stream")
            end.record(stream)
            records[label].append((first, end, elapsed))
            return out
        return wrapped

    with ExitStack() as stack:
        for label, (owner, name) in targets.items():
            original = getattr(owner, name)
            stack.enter_context(patch.object(owner, name, instrument(original, label)))
        e0, e1 = event(), event()
        cuda.synchronize(device)
        t0 = clock()
        e0.record(stream)
        result = render()
        if cuda.current_stream(device) != stream:
            raise ValueError("Render changed the current CUDA stream")
        e1.record(stream)
        cuda.synchronize(device)
        total_wall = (clock() - t0) * 1000.0

    def valid(x):
        if not math.isfinite(x) or x < 0:
            raise ValueError("Invalid measured stage interval")
        return x

    row = {"wall_ms": valid(total_wall), "cuda_interval_ms": valid(e0.elapsed_time(e1)), "stages": {}}
    for label, rec in records.items():
        if len(rec) != EXPECTED[label]:
            raise ValueError("Unexpected stage call count: " + label)
        row["stages"][label] = {
            "calls": len(rec),
            "host_interval_ms": sum(valid(dt) for _, _, dt in rec),
            "cuda_interval_ms": sum(valid(a.elapsed_time(b)) for a, b, _ in rec),
        }
    return result, row
