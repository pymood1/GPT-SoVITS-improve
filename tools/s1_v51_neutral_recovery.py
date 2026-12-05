"""Read-only neutral pitch controls on locked archived Zeroth speech."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil

from tools.kaggle_s1_stock_v5dev_exact_v50 import SOURCE_KERNEL, SOURCE_SHA, SHA, DIGEST
from tools.s1_pitch_neutral_audit import audit

FOLDER = "expanded-alignment/ko_guard"


def first_targets(manifest):
    if (manifest.get("dataset") != "kresnik/zeroth_korean" or manifest.get("split") != "test"
            or manifest.get("license") != "CC-BY-4.0" or manifest.get("sample_rate") != 16000
            or manifest.get("verified_same_speaker") is not True or len(manifest["pairs"]) != 2
            or not SHA.fullmatch(manifest["revision"])):
        raise ValueError("Wrong natural-speech source")
    selected, speakers = [], set()
    for pair in manifest["pairs"]:
        item = pair["targets"][0]
        name, digest = item["path"], item["pcm_sha256"]
        speaker = pair["speaker_id"]
        if (str(item["speaker_id"]) != str(speaker) or str(speaker) in speakers
                or not re.fullmatch(r"[A-Za-z0-9_-]{1,100}[.]wav", name)
                or not DIGEST.fullmatch(digest) or name == pair["reference"]["path"]):
            raise ValueError("Wrong target identity")
        selected.append((name, digest))
        speakers.add(str(speaker))
    if len(set(name for name, _ in selected)) != 2:
        raise ValueError("Duplicate target WAV")
    return selected


def recover(fetch, tmp):
    def read(relative, cap):
        path = Path(fetch(relative))
        if not path.is_file() or not 0 < path.stat().st_size <= cap:
            raise ValueError("Unexpected archive file")
        return path

    source = json.loads(read("s1-next-result.json", 2_000_000).read_text())
    if (source.get("code_sha") != SOURCE_SHA or source.get("status") != "completed"
            or source.get("actual_cases") != 432 or not source.get("workers")
            or any(source["workers"].values())):
        raise ValueError("Archive manifest mismatch")
    manifest = json.loads(read(FOLDER + "/manifest.json", 1_000_000).read_text())
    targets = first_targets(manifest)
    local = []
    for i, (name, expected) in enumerate(targets, 1):
        audio = read(FOLDER + "/" + name, 322_000)
        with audio.open("rb") as f:
            actual = hashlib.file_digest(f, "sha256").hexdigest()
        if actual != expected:
            raise ValueError("Archived WAV digest mismatch")
        destination = tmp / f"target-{i}.wav"
        shutil.copyfile(audio, destination)
        local.append(destination)
    return dict(source_dataset="kresnik/zeroth_korean", source_revision=manifest["revision"],
                attribution="Zeroth Project / OpenSLR SLR40 (CC BY 4.0)",
                research_only=True, fixed_speakers=2, controls=audit(local))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    args = p.parse_args()
    try:
        import kagglehub
        def fetch(path):
            return kagglehub.notebook_output_download(SOURCE_KERNEL + "/versions/1", path=path)
        print(json.dumps(recover(fetch, args.work), allow_nan=False, sort_keys=True))
    except Exception as exc:
        p.exit(2, "V51 recovery failed (" + type(exc).__name__ + ")\n")


if __name__ == "__main__":
    main()
