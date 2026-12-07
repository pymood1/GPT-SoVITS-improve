"""Read exact V17 and V19 prior guards; export counts only, never the manifest."""
import argparse
import json
import re
from pathlib import Path
import shutil
import subprocess
import sys

from tools.kaggle_s1_stock_v5dev_exact_v50 import SOURCE_KERNEL, SOURCE_SHA
from tools.s1_zeroth_heldout_preflight import REV, read_inventory, select, text_key

V19_KERNEL = "pymood1/gpt-sovits-s1-next-45973236470"
V19_SHA = "4a5958855b4b19fc413f0982d1381c34b16a31f8"
V24_KERNEL = "pymood1/gpt-sovits-s1-next-46107716436"
V24_SHA = "27fc4a289f8a437665c9657e8d1743a0a4cf5979"
PARQUET_SHA = "2f6382b902622ede1bf35e5a167a9b06b0f1b8c896e1947324b8b5180fca7502"


def validate_prior(result, manifest, *, sha=SOURCE_SHA, cases=432, speakers=2, split="test", targets=2):
    if (result.get("code_sha") != sha or result.get("status") != "completed"
            or result.get("actual_cases") != cases):
        raise ValueError("Unexpected historical receipt")
    pairs = manifest.get("pairs", [])
    if (manifest.get("dataset") != "kresnik/zeroth_korean" or manifest.get("split") != split
            or manifest.get("revision") != REV or manifest.get("license") != "CC-BY-4.0"
            or manifest.get("sample_rate") != 16000 or manifest.get("verified_same_speaker") is not True
            or len(pairs) != speakers or len({str(row["speaker_id"]) for row in pairs}) != speakers
            or any(len(row.get("targets", [])) != targets for row in pairs)):
        raise ValueError("Unexpected historical guard metadata")


def manifest_keys(manifest):
    speakers, texts, pcm = set(), set(), set()
    for pair in manifest["pairs"]:
        speakers.add(str(pair["speaker_id"]))
        for row in (pair["reference"], *pair["targets"]):
            text = text_key(row["text"])
            digest = row["sha256"]
            if not text or not re.fullmatch(r"[0-9a-f]{64}", digest):
                raise ValueError("Malformed provenance row")
            texts.add(text)
            pcm.add(digest)
    return speakers, texts, pcm


def audit_known_history(groups, tests, extra):
    blocked = tuple(set().union(*(keys[i] for keys in tests)) for i in range(3))
    unchanged, _ = select(groups, *blocked)
    allowed_speakers = set(groups) - blocked[0]
    eligible = [row for speaker in allowed_speakers for row in groups[speaker]
                if row[1] not in blocked[1] and row[2] not in blocked[2]]
    overlaps = {}
    for label, (speakers, texts, pcm) in extra.items():
        overlaps[label] = {
            "archived_speakers": len(speakers),
            "archived_unique_transcripts": len(texts),
            "archived_unique_pcm_hashes": len(pcm),
            "matching_remaining_speakers": len(speakers & allowed_speakers),
            "matching_remaining_transcripts": len({r[1] for r in eligible} & texts),
            "matching_remaining_pcm_hashes": len({r[2] for r in eligible} & pcm),
        }
    final = tuple(blocked[i].union(*(keys[i] for keys in extra.values())) for i in range(3))
    kept, _ = select(groups, *final)
    return {"verified_known_sources": overlaps, "bundles_before_extra_exclusions": unchanged,
            "bundles_after_extra_exclusions": kept}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("private", type=Path)
    args = parser.parse_args()
    import kagglehub
    from huggingface_hub import hf_hub_download

    def safe_read(kernel, name):
        f = Path(kagglehub.notebook_output_download(kernel + "/versions/1", path=name))
        if not f.is_file() or not 0 < f.stat().st_size < 1_000_000:
            raise ValueError("Unexpected archived manifest size")
        return f

    history = [
        (SOURCE_KERNEL, SOURCE_SHA, 432, 2, "expanded-alignment/ko_guard/manifest.json"),
        (V19_KERNEL, V19_SHA, 112, 4, "dual-track-v19/ko/manifest.json"),
    ]
    args_prior = []
    seen_speakers = set()
    test_keys = []
    for i, (kernel, sha, cases, speakers, path) in enumerate(history):
        result = json.loads(safe_read(kernel, "s1-next-result.json").read_text())
        guard = safe_read(kernel, path)
        manifest = json.loads(guard.read_text())
        validate_prior(result, manifest, sha=sha, cases=cases, speakers=speakers)
        identities = {str(row["speaker_id"]) for row in manifest["pairs"]}
        if seen_speakers.intersection(identities):
            raise ValueError("V19 test speakers overlap V17 test speakers")
        seen_speakers.update(identities)
        test_keys.append(manifest_keys(manifest))
        local = args.private / f"prior-{i}.json"
        shutil.copyfile(guard, local)
        args_prior.extend(["--prior-manifest", str(local)])
    parquet = hf_hub_download("kresnik/zeroth_korean", "data/test-00000-of-00001.parquet",
                              repo_type="dataset", revision=REV)
    result = subprocess.check_output(
        [sys.executable, "-m", "tools.s1_zeroth_heldout_preflight", parquet,
         "--expect-sha256", PARQUET_SHA, "--decode-pcm", *args_prior],
        text=True, timeout=120)
    summary = json.loads(result)
    if summary["prior_manifests_checked"] != 2 or summary["excluded_speaker_count"] != 6:
        raise ValueError("Historical exclusion did not happen")
    if summary["historical_pcm_hashes_checked"] < 18:
        raise ValueError("Decoded history exclusion was not exercised")
    if summary["historical_pcm_hashes_found_in_source"] != summary["historical_pcm_hashes_checked"]:
        raise ValueError("Archived audio hashes do not match the pinned PCM inventory")
    provenance = [
        ("V17 replay training", SOURCE_KERNEL, SOURCE_SHA, 432, 3,
         "expanded-alignment/ko_train/manifest.json"),
        ("V24 solver evaluation", V24_KERNEL, V24_SHA, 320, 2,
         "ko-factorial-v24/ko/manifest.json"),
    ]
    extra = {}
    for label, kernel, sha, cases, n_targets, path in provenance:
        receipt = json.loads(safe_read(kernel, "s1-next-result.json").read_text())
        manifest = json.loads(safe_read(kernel, path).read_text())
        validate_prior(receipt, manifest, sha=sha, cases=cases,
                       speakers=8, split="train", targets=n_targets)
        extra[label] = manifest_keys(manifest)
    inventory, _, _, _ = read_inventory(parquet, decode_pcm=True)
    audit = audit_known_history(inventory, test_keys, extra)
    if audit["bundles_before_extra_exclusions"] != summary["complete_candidate_bundles"]:
        raise ValueError("Historical exclusions do not reproduce the pinned baseline")
    summary["known_provenance_audit"] = audit
    summary.update(history_guard="V17 ko_guard and V19 ko test", candidate_training_disjointness_verified=False)
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        raise SystemExit("V53 sanitized failure: " + type(exc).__name__) from None
