"""V36 isolated worker: reproduce CPU pair lock, then render two arms per fresh target."""
import argparse
import json
import tempfile
from pathlib import Path


def main(meta, output, revision):
    import torch
    from TTS_infer_pack.TTS import TTS, TTS_Config
    from tools.evaluate_s1_next_waveforms import features
    from tools.s1_cv22_audio_preflight import download
    from tools.s1_synthetic_mixed_v30 import assets_for
    from tools.s1_v33_waveforms import materialize
    from tools.s1_v33_worker import decode_source
    from tools.s1_v35_panel import ARMS
    from tools.s1_v35_renderer import render_v5_same_cross
    from tools.s1_v36_feasibility import fresh_pool, measure, observed_lock
    from tools.s1_v36_panel import materialized_panel
    from tools.s1_waveform_frontend import ensure_worker_nltk

    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    rows, previous_audit, blocked = fresh_pool(meta)
    blobs = download(rows)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")

    with tempfile.TemporaryDirectory() as tmp:
        cfg = TTS_Config({"custom": dict(TTS_Config.default_configs["v5dev"],
                                         device="cuda:0", is_half=False)})
        cfg.configs_path = str(Path(tmp) / "tts.yaml")
        engine = TTS(cfg)
        ensure_worker_nltk()
        assets_for(engine, revision)
        engine.text_preprocessor.multilingual_bert = None
        if engine.precision != torch.float32:
            raise ValueError("FP32 renderer required")

        cached = {}
        def count_phones(text):
            entry = cached.get(text)
            if entry is None:
                x, bert = features(engine, text, language="all_ko")
                if torch.count_nonzero(bert).item():
                    raise ValueError("Korean frontend does not satisfy no-BERT contract")
                entry = (x, bert)
                cached[text] = entry
            return entry[0].shape[-1]

        with torch.inference_mode():
            observed = measure(rows, blobs, count_phones)
        locked = observed_lock(observed, previous_audit, blocked)
        panel = materialized_panel(observed, locked)
        by_id = {r["id"]: r for r in rows}
        paths, waves = {}, {}
        for case in panel["cases"]:
            for role in ("target", "same_prompt", "cross_prompt"):
                id_ = case[role]["id"]
                if id_ not in paths:
                    path = output / f"input-{len(paths):02d}.wav"
                    waves[id_] = decode_source(blobs[by_id[id_]["clip"]], path)
                    paths[id_] = path

        def frontend(row):
            text = row["text"]
            if text[-1] not in ".!?。！？":
                text += "."
            return paths[row["id"]], *cached[text]

        def raw(row):
            return waves[row["id"]]

        def render(case):
            return render_v5_same_cross(engine, frontend, case)
        request, metrics = materialize(panel, raw, render, output / "wav", arms=ARMS)
    (output / "private-result.json").write_text(json.dumps(
        dict(panel=panel, request=request, waveforms=metrics), ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("meta", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("revision")
    args = parser.parse_args()
    main(args.meta, args.output, args.revision)
