"""Stable project release launcher. Never publish private model bundles."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

REPO = "https://github.com/pymood1/GPT-SoVITS-improve.git"
V1_SHA = "530c5feff4ac39c30b2da30bf7298f1e77b3060b"
V1_REF = "release/v1-runtime"


def git(*args, cwd=None):
    return subprocess.check_output(["git", *args], cwd=cwd, text=True).strip()


def validate_bundle(bundle):
    bundle = Path(bundle).resolve(strict=True)
    manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("git_commit") != V1_SHA:
        raise ValueError("Expected the verified V1 bundle and its exact runtime SHA")
    for name in ("GPT-s1v3.ckpt", "SoVITS-v5dev-r32-075.pth"):
        if not (bundle / name).is_file() or name not in manifest.get("sha256", {}):
            raise ValueError("Missing V1 model or recorded checksum")
    return bundle


def prepare_runtime(runtime):
    runtime = Path(runtime).resolve()
    if not runtime.exists():
        runtime.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--single-branch", "--branch", V1_REF, REPO, str(runtime)], check=True)
        subprocess.run(["git", "checkout", "--detach", V1_SHA], cwd=runtime, check=True)
    if git("rev-parse", "HEAD", cwd=runtime) != V1_SHA:
        raise ValueError("Runtime must be exactly V1; use a separate checkout, not main or research")
    if git("status", "--porcelain", "--untracked-files=no", cwd=runtime):
        raise ValueError("Tracked runtime files have local changes")
    return runtime


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bundle", type=Path, required=True, help="Extracted private V1 bundle directory")
    p.add_argument("--runtime", type=Path, required=True, help="Separate V1 runtime checkout")
    p.add_argument("--prepare-only", action="store_true", help="Prepare pinned checkout without launching")
    p.add_argument("--share", action="store_true", help="Explicitly allow a public Gradio tunnel")
    args = p.parse_args()
    bundle = validate_bundle(args.bundle)
    runtime = prepare_runtime(args.runtime)
    if args.prepare_only:
        print("V1 runtime pinned:", runtime)
        print("Install runtime dependencies and required pretrained assets before launching.")
        return
    cmd = [sys.executable, str(runtime / "tools/practical_v5.py"), "--repo", str(runtime), "--bundle", str(bundle)]
    if args.share:
        cmd.append("--share")
    subprocess.run(cmd, cwd=runtime, check=True)


if __name__ == "__main__":
    main()
