"""Opt-in diagnostic only: synchronized stage attribution, not throughput."""
from collections import defaultdict
from contextlib import ExitStack, contextmanager
from functools import wraps
import time


def _encode_stage(args, kwargs):
    ge = args[3] if len(args) > 3 else kwargs.get("ge")
    return "s2_ref_encode" if ge is None else "s2_target_encode"


def _restore(obj, name, previous, existed):
    if existed:
        setattr(obj, name, previous)
    elif name in vars(obj):
        delattr(obj, name)


@contextmanager
def capture_stages(engine, sync, clock_ns=time.perf_counter_ns):
    samples = defaultdict(list)
    with ExitStack() as stack:
        def install(obj, name, select):
            bound = getattr(obj, name)
            existed = name in vars(obj)
            previous = vars(obj).get(name)

            @wraps(bound)
            def wrapped(*args, **kw):
                stage = select(args, kw) if callable(select) else select
                sync()
                start = clock_ns()
                result = bound(*args, **kw)
                sync()
                samples[stage].append(clock_ns() - start)
                return result

            setattr(obj, name, wrapped)
            stack.callback(_restore, obj, name, previous, existed)

        install(engine.text_preprocessor, "preprocess", "target_frontend")
        # The pinned serial, non-accelerated route assigns its infer_panel
        # from this method each request. Restore both attributes on exit.
        ar = engine.t2s_model.model
        stack.callback(_restore, ar, "infer_panel", vars(ar).get("infer_panel"),
                       "infer_panel" in vars(ar))
        install(ar, "infer_panel_naive_batched", "s1_ar")
        install(engine.vits_model, "decode_encp", _encode_stage)
        install(engine, "_reference_mel", "s2_reference_mel")
        install(engine.vits_model.cfm, "inference", "s2_cfm")
        install(engine.vocoder, "forward", "vocoder")
        install(engine, "audio_postprocess", "pcm")
        install(engine, "empty_cache", "teardown")
        yield samples


def summarize_stages(samples, elapsed_ms):
    required = (
        "target_frontend", "s1_ar", "s2_ref_encode", "s2_target_encode",
        "s2_reference_mel", "s2_cfm", "vocoder", "pcm", "teardown",
    )
    if set(samples) != set(required) or any(not samples[k] for k in required):
        raise ValueError("Profiling did not traverse the complete pinned serial v5dev path")
    if not (len(samples["s2_ref_encode"]) == len(samples["s2_target_encode"]) ==
            len(samples["s2_reference_mel"]) == len(samples["vocoder"])):
        raise ValueError("Profiling saw inconsistent serial segment counts")
    stages = {k: {"calls": len(samples[k]), "ms": sum(samples[k]) / 1e6}
              for k in required}
    residual = elapsed_ms - sum(row["ms"] for row in stages.values())
    if residual < -0.01:
        raise ValueError("Profiled stages were not disjoint")
    return {"synchronized_total_ms": elapsed_ms, "stage_ms": stages,
            "unattributed_ms": max(0.0, residual)}
