"""Score identical human controls with a fixed, blinded subset and two CPU ASRs."""
import argparse
from collections import defaultdict
import hashlib
import io
import json
from pathlib import Path

import pyarrow.parquet as pq
import soundfile as sf

from tools.s1_common_voice_reference_drift import norm, distance, REV

DATA_SHA = "ff79b810e6225bb97b8f159b89e85f6160013a1e20a626fd41cc2e804fdb3b23"
SEED = "ko-human-control-v1-20261206"
MODELS = {
    "whisper_base": ("Systran/faster-whisper-base", "a80717a3a48b1b28aa687bca146cb7301feae1b1"),
    "xlsr": ("w11wo/wav2vec2-xls-r-300m-korean", "f4fca3a9fab96ebfa2e21d03979220bbdd156f5f"),
}


def select(table):
    by = defaultdict(list)
    for row in table:
        dur = row["duration"]
        band = "short" if 3 <= dur < 8 else "long" if 8 <= dur <= 18 else None
        if band:
            by[band].append(row)
    out = []
    for band in ("short", "long"):
        candidates = sorted(by[band], key=lambda r: hashlib.sha256(
            (SEED + "\0" + r["id"]).encode()).hexdigest())
        if len(candidates) < 12:
            raise ValueError("Underfilled duration stratum")
        out.extend((band, r) for r in candidates[:12])
    if len({r["id"] for _, r in out}) != 24:
        raise ValueError("Duplicate source clip")
    return out


def summarize(items, transcribe):
    report = {}
    for band, row in items:
        wave, rate = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32")
        if rate != 16000 or wave.ndim != 1 or not len(wave):
            raise ValueError("Unexpected human control audio format")
        hyp = norm(transcribe(wave))
        for k in ("all", band):
            s = report.setdefault(k, dict(rows=0, empty=0, spoken_edits=0, spoken_chars=0,
                                        written_edits=0, written_chars=0))
            s["rows"] += 1
            s["empty"] += not hyp
            for name, field in (("spoken", "text_tn"), ("written", "text_itn")):
                ref = norm(row[field])
                if not ref:
                    raise ValueError("Empty human reference")
                s[name+"_chars"] += len(ref)
                s[name+"_edits"] += distance(ref, hyp)
    for s in report.values():
        for name in ("spoken", "written"):
            s[name+"_micro_cer_pct"] = round(100*s[name+"_edits"]/s[name+"_chars"], 4)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parquet", type=Path)
    p.add_argument("scorer", choices=MODELS)
    args = p.parse_args()
    with args.parquet.open("rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest() != DATA_SHA:
            p.error("Control source changed")
    from huggingface_hub import snapshot_download
    name, revision = MODELS[args.scorer]
    if args.scorer == "whisper_base":
        from faster_whisper import WhisperModel
        model = WhisperModel(snapshot_download(name, revision=revision,
                             allow_patterns=["*.json", "model.bin", "vocabulary.*"]),
                             device="cpu", compute_type="int8", cpu_threads=4)
        def transcribe(w):
            seg, _ = model.transcribe(w, language="ko", beam_size=1, temperature=0,
                                      condition_on_previous_text=False, vad_filter=False)
            return "".join(s.text for s in seg)
    else:
        import torch
        from transformers import AutoModelForCTC, AutoProcessor
        torch.set_num_threads(4)
        path = snapshot_download(name, revision=revision,
                                 allow_patterns=["*.json", "model.safetensors"])
        model = AutoModelForCTC.from_pretrained(path, local_files_only=True,
                                                     use_safetensors=True).eval()
        processor = AutoProcessor.from_pretrained(path, local_files_only=True)
        def transcribe(w):
            with torch.inference_mode():
                inp = processor(w, sampling_rate=16000, return_tensors="pt").input_values
                ids = model(inp).logits.argmax(-1)
                return processor.batch_decode(ids)[0]
    table = pq.ParquetFile(args.parquet).read(
        columns=["id","duration","text_tn","text_itn","audio"]).to_pylist()
    subset = select(table)
    print(json.dumps(dict(scope="Unmodified human audio, score calibration only",
                          source_revision=REV, model=name, model_revision=revision,
                          audio_count=len(subset), seed=SEED, strata=summarize(subset,transcribe)),
                     indent=2))


if __name__ == "__main__":
    main()
