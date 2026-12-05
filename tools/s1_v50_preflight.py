"""Read-only V50 source and recent kernel check. No submission here."""
from concurrent.futures import ThreadPoolExecutor
import csv
import io
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

from tools import kaggle_s1_stock_v5dev_exact_v50 as v50

PREFIX = "gpt-sovits-s1-next"
SLUG = re.compile(r"pymood1/gpt-sovits-s1-next-[0-9]{1,18}")
TERMINAL = {"complete", "completed", "error", "failed", "cancelled", "canceled"}
ACTIVE = {"queued", "pending", "running", "starting", "submitted", "initializing"}
RELATIVE = "expanded-alignment/ko_guard"
LIMIT = 12


def recent_slugs(raw):
    rows = csv.DictReader(io.StringIO(raw))
    if not rows.fieldnames or "ref" not in rows.fieldnames:
        raise ValueError("Unrecognized kernel list schema")
    slugs = list(dict.fromkeys(r["ref"] for r in rows if SLUG.fullmatch(r.get("ref") or "")))
    if not 0 < len(slugs) <= LIMIT:
        raise ValueError("No bounded recent kernel list")
    return slugs


def parse_status(raw):
    match = re.search(r'has status ["\x27]?(?:KernelWorkerStatus\.)?([A-Za-z_]+)', raw, re.I)
    state = match.group(1).lower() if match else None
    if state in TERMINAL:
        return "terminal"
    if state in ACTIVE:
        return "active"
    raise ValueError("Unknown kernel status")


def check_recent():
    args = ["kaggle", "kernels", "list", "-m", "-s", PREFIX, "--page-size", str(LIMIT),
            "-v", "--sort-by", "dateRun"]
    def capture(cmd):
        return subprocess.run(cmd, timeout=22, check=True, text=True,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE).stdout
    slugs = recent_slugs(capture(args))
    with ThreadPoolExecutor(max_workers=4) as pool:
        states = list(pool.map(lambda s: parse_status(capture(["kaggle", "kernels", "status", s])), slugs))
    if "active" in states:
        raise ValueError("A recent research kernel is still active")
    return len(states)


def check_source(read_file, root):
    mount = root / v50.SOURCE_SLUG
    folder = mount / RELATIVE
    folder.mkdir(parents=True)
    dest = folder / "manifest.json"
    def copy(path, output, cap):
        src = Path(read_file(path))
        if not src.is_file() or not 0 < src.stat().st_size <= cap:
            raise ValueError("Missing or unexpectedly large source file")
        shutil.copyfile(src, output)

    copy("s1-next-result.json", mount / "s1-next-result.json", 2_000_000)
    copy(RELATIVE + "/manifest.json", dest, 1_000_000)
    name = json.loads(dest.read_text())["pairs"][0]["reference"]["path"]
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,100}[.]wav", name):
        raise ValueError("Unsafe mounted source filename")
    copy(RELATIVE + "/" + name, folder / name, 322_000)
    _, _, revision = v50.source_reference(root)
    return revision


def main():
    import os
    import sys
    step = "recent_status"
    try:
        checked = check_recent()
        step = "source"
        with tempfile.TemporaryDirectory(prefix="v50-readonly-") as tmp:
            os.environ["KAGGLEHUB_CACHE"] = str(Path(tmp) / "cache")
            import kagglehub
            def fetch(path):
                return kagglehub.notebook_output_download(v50.SOURCE_KERNEL + "/versions/1", path=path)
            revision = check_source(fetch, Path(tmp)/"mount")
        print(json.dumps({"source_verified": True, "dataset_revision": revision,
                          "recent_terminal_kernels": checked, "quota_verified": False}))
    except Exception as exc:
        sys.exit("V50 preflight stopped (" + step + ", " + type(exc).__name__ + ")")


if __name__ == "__main__":
    main()
