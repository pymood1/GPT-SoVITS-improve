"""Start the local original v5dev API; only reference mel reuse is changed."""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]
CONFIG = "GPT_SoVITS/configs/stock_v5dev_exact.yaml"
PRETRAINED = "GPT_SoVITS/pretrained_models"
STOCK = {
    "s1v3.ckpt": "87133414860ea14ff6620c483a3db5ed07b44be42e2c3fcdad65523a729a745a",
    "gsv-v5-pretrained/s2Gv5dev.pth": "16c11fc588a9229a479316a11fc0f518087e79773f5271666a90b39d50460407",
    "gsv-v5-pretrained/vocoder.pth": "b7543c83222aa2105bb4efb56845086bc5f2eeba61243d723ffa062052b3221f",
}


def verify(root):
    for relative, wanted in STOCK.items():
        path = root / PRETRAINED / relative
        with path.open("rb") as source:
            digest = hashlib.sha256()
            for chunk in iter(lambda: source.read(1 << 20), b""):
                digest.update(chunk)
        if digest.hexdigest() != wanted:
            raise ValueError("Not the pinned stock checkpoint: " + relative)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=9880)
    parser.add_argument("--baseline", action="store_true", help="Same models and API, no added cache")
    args = parser.parse_args()
    if not 1024 <= args.port <= 65535:
        parser.error("port must be between 1024 and 65535")
    try:
        verify(ROOT)
    except (OSError, ValueError) as error:
        parser.exit(1, str(error) + "\n")
    env = {key: value for key, value in os.environ.items() if not key.startswith('GSV_DBCACHE')}
    env.update(GSV_EXACT_REF_MEL_CACHE="0" if args.baseline else "1", GSV_DBCACHE="off")
    # TTS_Config updates its config file. Leave the checkout untouched.
    with tempfile.TemporaryDirectory(prefix="stock-v5dev-") as folder:
        config = shutil.copyfile(ROOT / CONFIG, Path(folder) / "tts.yaml")
        return subprocess.call([sys.executable, "api_v2.py", "-c", config,
                                "-a", "127.0.0.1", "-p", str(args.port)], cwd=ROOT, env=env)


if __name__ == "__main__":
    raise SystemExit(main())
