"""Read exact V17 and V19 prior guards; export counts only, never the manifest."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

from tools.kaggle_s1_stock_v5dev_exact_v50 import SOURCE_KERNEL, SOURCE_SHA
from tools.s1_zeroth_heldout_preflight import REV

V19_KERNEL = "pymood1/gpt-sovits-s1-next-45973236470"
V19_SHA = "4a5958855b4b19fc413f0982d1381c34b16a31f8"
PARQUET_SHA = "2f6382b902622ede1bf35e5a167a9b06b0f1b8c896e1947324b8b5180fca7502"


def validate_prior(result, manifest, *, sha=SOURCE_SHA, cases=432, speakers=2):
    if (result.get("code_sha") != sha or result.get("status") != "completed"
            or result.get("actual_cases") != cases):
        raise ValueError("Unexpected historical receipt")
    pairs = manifest.get("pairs", [])
    if (manifest.get("dataset") != "kresnik/zeroth_korean" or manifest.get("split") != "test"
            or manifest.get("revision") != REV or manifest.get("license") != "CC-BY-4.0"
            or manifest.get("sample_rate") != 16000 or manifest.get("verified_same_speaker") is not True
            or len(pairs) != speakers or len({str(row["speaker_id"]) for row in pairs}) != speakers
            or any(len(row.get("targets", [])) < 2 for row in pairs)):
        raise ValueError("Unexpected historical guard metadata")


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
    for i, (kernel, sha, cases, speakers, path) in enumerate(history):
        result = json.loads(safe_read(kernel, "s1-next-result.json").read_text())
        guard = safe_read(kernel, path)
        manifest = json.loads(guard.read_text())
        validate_prior(result, manifest, sha=sha, cases=cases, speakers=speakers)
        identities = {str(row["speaker_id"]) for row in manifest["pairs"]}
        if seen_speakers.intersection(identities):
            raise ValueError("V19 test speakers overlap V17 test speakers")
        seen_speakers.update(identities)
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
    summary.update(history_guard="V17 ko_guard and V19 ko test", candidate_training_disjointness_verified=False)
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        raise SystemExit("V53 sanitized failure: " + type(exc).__name__) from None
