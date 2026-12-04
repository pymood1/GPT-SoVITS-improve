"""Fetch the already-pinned complete noncommercial Seoul source off-model."""
import argparse
from pathlib import Path
from shutil import disk_usage
import sys
from urllib.request import Request,urlopen

from tools.s1_v39_fetch_sound import download
from tools.s1_v39_panel import SOUND_SHA
from tools.s1_v39_seoul_metadata import SOURCE_SHA256, SOURCE_URL

def fetch(data):
    from hashlib import sha256

    data.mkdir(mode=0o700,parents=True,exist_ok=False)
    if disk_usage(data).free<6_500_000_000:
        raise ValueError("Insufficient bounded staging disk")
    labels=data/"label.tgz"
    with urlopen(Request(SOURCE_URL,headers={"Accept-Encoding":"identity"}),timeout=60) as incoming:
        n=0
        h=sha256()
        with labels.open("xb") as output:
            while block:=incoming.read(2**20):
                n+=len(block)
                if n>65_000_000:
                    raise ValueError("Oversized annotation archive")
                h.update(block)
                output.write(block)
    if h.hexdigest()!=SOURCE_SHA256 or download(data)!=SOUND_SHA:
        raise ValueError("Seoul source differs from CPU witness")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    a=p.parse_args()
    try:
        fetch(a.data)
    except Exception as e:
        print(f"Pinned Seoul source failed ({type(e).__name__})",file=sys.stderr)
        raise SystemExit(1) from None
