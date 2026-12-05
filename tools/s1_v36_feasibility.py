"""Find fresh reciprocal speaker units without synthesis or exporting private records."""
import argparse
from contextlib import redirect_stderr, redirect_stdout
from hashlib import sha256
import json
import os
from pathlib import Path
import re

from tools.s1_cv22_short_real_inventory import (
    REPO, REVISION, blocked_from_private, build_groups, parse_durations, parse_tsv,
)
from tools.s1_v36_reciprocal import freeze_pairs


def _exclude(previous_audit, private_texts):
    return {r["speaker_id"] for r in previous_audit}, (set(private_texts) |
                                                     {r["text"] for r in previous_audit})


def observed_lock(observed, previous_audit, private_texts):
    old, blocked = _exclude(previous_audit, private_texts)
    return freeze_pairs(observed, blocked_speakers=old, blocked_texts=blocked)


def public_report(observed, previous_audit, private_texts):
    plan = observed_lock(observed, previous_audit, private_texts)
    count = len(plan["pairs"])
    return dict(status="completed", corpus_revision=REVISION,
                pair_manifest_sha256=plan["pair_manifest_sha256"], reciprocal_units=count,
                target_count=2*count, measured_rows=len(observed),
                excluded_audit_speakers=len({r["speaker_id"] for r in previous_audit}),
                minimum_units=plan["min_units"], enough_for_pilot=plan["eligible"],
                synthesis_performed=False, training_performed=False)


def fresh_pool(meta):
    from huggingface_hub import hf_hub_download
    from tools.s1_v33_worker import inventory

    _, old_audit = inventory(meta)  # Verifies pinned V33 inventory counts and exclusions.
    private_texts = blocked_from_private(meta)
    old, blocked = _exclude(old_audit, private_texts)

    def fetch(name):
        return hf_hub_download(REPO, "transcript/ko/" + name, repo_type="dataset", revision=REVISION)

    durations = parse_durations(fetch("clip_durations.tsv"))
    rows = [r for split in ("train", "dev", "test")
            for r in parse_tsv(fetch(split + ".tsv"), split, durations)
            if r["speaker_id"] not in old]
    groups = build_groups(rows, blocked)
    candidates = sorted((r for group in groups.values() if len(group) >= 2
                         for r in group.values()), key=lambda r: r["id"])
    return candidates, old_audit, private_texts


def measure(rows, audio, phone_count):
    from tools.s1_cv22_audio_preflight import decode_mp3
    measured = []
    for row in rows:
        pcm = decode_mp3(audio[row["clip"]]).astype("<f4", copy=False)
        text = row["text"]
        if text[-1] not in ".!?。！？":
            text += "."
        measured.append(dict(row, decoded_seconds=pcm.size / 16000,
                             pcm_sha256=sha256(pcm.tobytes()).hexdigest(),
                             phone_count=phone_count(text)))
    return measured


def run(meta):
    import torch
    from tools.s1_cv22_audio_preflight import download
    from tools.s1_v35_feasibility import frontend_class
    from tools.s1_waveform_frontend import ensure_worker_nltk

    cls = frontend_class(Path(__file__).resolve().parents[1] / "GPT_SoVITS")
    ensure_worker_nltk()
    front = cls(None, None, torch.device("cpu"), use_multilingual_bert=False, is_half=False)

    def phones(text):
        features, bert, _ = front.segment_and_extract_feature_for_text(text, "all_ko", "v5dev")
        count = len(features)
        if not count or tuple(bert.shape) != (1024, count) or torch.count_nonzero(bert).item():
            raise ValueError("Unexpected Korean frontend behavior")
        return count

    rows, prev, blocked = fresh_pool(meta)
    audio = download(rows)
    with torch.inference_mode():
        observed = measure(rows, audio, phones)
    return public_report(observed, prev, blocked)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("private_manifest_root", type=Path)
    args = parser.parse_args()
    try:
        with open(os.devnull, "w") as sink, redirect_stdout(sink), redirect_stderr(sink):
            result = run(args.private_manifest_root)
        print(json.dumps(result, allow_nan=False, sort_keys=True))
    except ModuleNotFoundError as exc:
        name = exc.name or ""
        name = name if re.fullmatch(r"[a-zA-Z0-9_.]{1,80}", name) else "unknown"
        raise SystemExit(f"V36 feasibility failed (missing module: {name}); no pair report") from None
    except Exception as exc:
        raise SystemExit(f"V36 feasibility failed ({type(exc).__name__}); no pair report") from None
