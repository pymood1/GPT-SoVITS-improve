"""Count exact reference pairs on the locked V33 panel; never render or train."""
import argparse
from contextlib import redirect_stderr, redirect_stdout
import json
import math
import os
import tempfile
from pathlib import Path

from tools.s1_prompt_match import MAX_SEC, MIN_PAIRED, MIN_SEC, plan_pairs
from tools.s1_v33_panel import freeze_panel
from tools.s1_v34_gain import V33_MANIFEST


def _v33_cal(cal):
    return [r for r in cal if 3.2 <= r["seconds"] <= 4.5
            and MIN_SEC <= r["decoded_seconds"] <= MAX_SEC]


def locked_plan(cal, aud, *, expected_digest=V33_MANIFEST):
    cal = _v33_cal(cal)
    panel = freeze_panel(cal, aud)
    if panel["manifest_sha256"] != expected_digest or len(panel["cases"]) != 16:
        raise ValueError("Could not reconstruct locked V33 panel")
    plan = plan_pairs([r["target"] for r in panel["cases"]], aud, cal)
    return panel, plan, cal


def public_report(cal, aud, *, expected_digest=V33_MANIFEST):
    panel, plan, _ = locked_plan(cal, aud, expected_digest=expected_digest)
    return dict(status="completed", locked_panel_sha256=panel["manifest_sha256"],
                pair_manifest_sha256=plan["pair_manifest_sha256"],
                matched_pairs=len(plan["pairs"]), tested_targets=plan["tested_targets"],
                omissions=plan["omissions"], min_pairs=MIN_PAIRED,
                enough_for_pilot=plan["enough_for_pilot"],
                frontend="v5dev/all_ko/CPU/no_bert", synthesis_performed=False,
                training_performed=False)


def frontend_class(package_root):
    """Use the real frontend without the package's eager renderer import."""
    import sys
    from importlib.machinery import ModuleSpec
    from importlib.util import module_from_spec

    cls_package = "TTS_infer_pack"
    source = package_root / cls_package
    if cls_package in sys.modules or not (source / "TextPreprocessor.py").is_file():
        raise RuntimeError("Expected isolated CPU frontend process")
    sys.path.insert(0, str(package_root))
    spec = ModuleSpec(cls_package, loader=None, is_package=True)
    spec.submodule_search_locations = [str(source)]
    sys.modules[cls_package] = module_from_spec(spec)
    from TTS_infer_pack.TextPreprocessor import TextPreprocessor
    return TextPreprocessor


def run(meta):
    import torch
    from tools.s1_cv22_audio_preflight import download
    from tools.s1_v33_worker import decode_source, eligible_prompts, inventory
    from tools.s1_waveform_frontend import ensure_worker_nltk

    TextPreprocessor = frontend_class(Path(__file__).resolve().parents[1] / "GPT_SoVITS")
    ensure_worker_nltk()
    front = TextPreprocessor(None, None, torch.device("cpu"),
                             use_multilingual_bert=False, is_half=False)
    cal, aud = inventory(meta)
    allowed = eligible_prompts(cal)
    cal = [r for r in cal if r["id"] in allowed]
    audio = download(cal + aud)

    def prepare(rows, directory, *, is_cal):
        cooked = []
        for row in rows:
            path = directory / "clip.wav"
            pcm, sr = decode_source(audio[row["clip"]], path)
            path.unlink()
            seconds = len(pcm) / sr
            if seconds <= 0 or not math.isfinite(seconds):
                raise ValueError("Invalid decoded length")
            if is_cal and not MIN_SEC <= seconds <= MAX_SEC:
                continue
            text = row["text"]
            if text[-1] not in ".!?。！？":
                text += "."
            phones, bert, _ = front.segment_and_extract_feature_for_text(text, "all_ko", "v5dev")
            if (not len(phones) or tuple(bert.shape) != (1024, len(phones))
                    or torch.count_nonzero(bert).item()):
                raise ValueError("Korean frontend does not match V33 no-BERT contract")
            cooked.append(dict(row, decoded_seconds=seconds, phone_count=len(phones)))
        return cooked

    with tempfile.TemporaryDirectory(prefix="s1-v35-feasibility-") as tmp, torch.inference_mode():
        parsed_cal = prepare(cal, Path(tmp), is_cal=True)
        parsed_aud = prepare(aud, Path(tmp), is_cal=False)
    return public_report(parsed_cal, parsed_aud)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("private_manifest_root", type=Path)
    args = parser.parse_args()
    try:
        with open(os.devnull, "w") as sink, redirect_stdout(sink), redirect_stderr(sink):
            result = run(args.private_manifest_root)
        print(json.dumps(result, sort_keys=True, allow_nan=False))
    except ModuleNotFoundError as exc:
        import re
        name = exc.name or ""
        if not re.fullmatch(r"[a-zA-Z0-9_.]{1,80}", name):
            name = "unknown"
        raise SystemExit(f"V35 feasibility failed (missing module: {name}); no pair report") from None
    except Exception as exc:
        raise SystemExit(f"V35 feasibility failed ({type(exc).__name__}); no pair report") from None
