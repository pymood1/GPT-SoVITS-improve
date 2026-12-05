"""Render and score-generate an independently preflighted V37 native panel."""
import argparse
import json
import tempfile
from pathlib import Path


DIAGNOSTIC = "v37-worker-diagnostic.json"
PHASES = frozenset(("imports", "preflight", "panel_lock", "decode", "model_load", "native_render", "seal",
                    "native_reference", "native_chunk_count", "native_pcm_format",
                    "native_duration", "native_padding", "native_silence", "native_measure"))
KINDS = frozenset(("ImportError", "ModuleNotFoundError", "ValueError", "RuntimeError",
                   "OSError", "TimeoutError", "TimeoutExpired", "AssertionError",
                   "TypeError", "KeyError", "IndexError", "other"))


def record_failure(path, phase, exc):
    if phase not in PHASES:
        raise ValueError("Invalid fixed phase")
    kind = type(exc).__name__
    path.write_text(json.dumps(dict(phase=phase, kind=kind if kind in KINDS else "other")))


def execute(meta, output, revision, state, *, factorial=False):
    import torch
    from TTS_infer_pack.TTS import TTS, TTS_Config
    from TTS_infer_pack.TextPreprocessor import TextPreprocessor
    from tools.s1_synthetic_mixed_v30 import assets_for
    from tools.s1_v33_waveforms import materialize
    from tools.s1_v33_worker import decode_source
    from tools.s1_v37_feasibility import prepare
    from tools.s1_v37_native import ARMS, native_pair, panel_from_lock
    if factorial:
        from tools.s1_v38_scores import ARMS, V37_PANEL_SHA

    state["phase"] = "preflight"
    observed, blobs, lock, _ = prepare(meta, loaded_frontend=TextPreprocessor)
    state["phase"] = "panel_lock"
    panel = panel_from_lock(observed, lock)  # Fail before loading models or synthesizing.
    if factorial and panel["manifest_sha256"] != V37_PANEL_SHA:
        raise ValueError("V38 requires exact previously scored V37 panel")
    state["phase"] = "decode"
    by_id = {r["id"]: r for r in observed}
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    paths, raw = {}, {}
    for case in panel["cases"]:
        for role in ("target", "baseline", "higher_overlap"):
            i = case[role]["id"]
            path = output / f"input-{len(paths):02d}.wav"
            waveform = decode_source(blobs[by_id[i]["clip"]], path)
            if role == "target":
                raw[i] = waveform
            paths[i] = path

    state["phase"] = "model_load"
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    with tempfile.TemporaryDirectory() as tmp:
        cfg = TTS_Config({"custom": dict(TTS_Config.default_configs["v5dev"],
                                         device="cuda:0", is_half=False)})
        cfg.configs_path = str(Path(tmp) / "tts.yaml")
        engine = TTS(cfg)
        assets_for(engine, revision)
        engine.text_preprocessor.multilingual_bert = None
        if engine.precision != torch.float32:
            raise ValueError("Unexpected TTS precision")
        state["phase"] = "native_render"
        audit = []
        def render(case):
            if not factorial:
                return native_pair(engine,case,paths)
            from tools.s1_v37_native import native_pcm
            from tools.s1_v38_boundary import run_factorial
            refs = dict(base=case["baseline"], high=case["higher_overlap"])
            def native(role):
                ref = refs[role]
                return native_pcm(engine, case, ref, paths[ref["id"]])
            waves, controls = run_factorial(engine, native, render_seed=case["render_seed"])
            audit.append(dict(case_id=case["case_id"], **controls))
            return {arm: (wave.astype("float32")/32768., sr) for arm,(wave,sr) in waves.items()}

        with torch.inference_mode():
            request, stats = materialize(panel, lambda r: raw[r["id"]], render, output / "wav", arms=ARMS)
    state["phase"] = "seal"
    (output / "private-result.json").write_text(json.dumps(
        dict(panel=panel, request=request, waveforms=stats, boundary_audit=audit), ensure_ascii=False, allow_nan=False))

def main(meta, output, revision, *, factorial=False):
    state = {"phase": "imports"}
    try:
        execute(meta, output, revision, state, factorial=factorial)
    except Exception as exc:
        record_failure(output.parent / DIAGNOSTIC, state["phase"], exc)
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("meta", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("revision")
    parser.add_argument("--factorial", action="store_true")
    args = parser.parse_args()
    main(args.meta, args.output, args.revision, factorial=args.factorial)
