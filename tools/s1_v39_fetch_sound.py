"""Resumable capped HTTP ranges of one official Seoul Corpus archive."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import json
import shutil
from urllib.request import Request, urlopen

from tools.s1_v39_seoul_sound import SOUND_BYTES, SOUND_ETAG, SOUND_URL, pinned_download

CHUNK=64*2**20
BLOCK=2**20
WORKERS=5


def ranges(total, chunk, prefix=0):
    if not 0<=prefix<=total or chunk<=0:
        raise ValueError("Invalid bounded transfer length")
    return [(a,min(total-1,a+chunk-1)) for a in range(prefix,total,chunk)]


def check_headers(response, a,b, *, total=SOUND_BYTES, etag=SOUND_ETAG):
    if (response.status!=206 or response.headers.get("ETag")!=etag
            or response.headers.get("Content-Range")!=f"bytes {a}-{b}/{total}"
            or response.headers.get("Content-Length")!=str(b-a+1)):
        raise ValueError("Unexpected official partial response")


def fetch_range(root, task):
    a,b=task
    path=root/f"range-{a:010}-{b:010}"
    if path.is_file() and path.stat().st_size==b-a+1:
        return path
    temp=path.with_suffix(".partial")
    for attempt in range(2):
        got=temp.stat().st_size if temp.exists() else 0
        if got>b-a+1:
            raise ValueError("Oversized partial file")
        if got==b-a+1:
            temp.replace(path)
            return path
        request=Request(SOUND_URL,headers={"Range":f"bytes={a+got}-{b}",
                                          "If-Match":SOUND_ETAG,
                                          "Accept-Encoding":"identity"})
        try:
            with urlopen(request,timeout=45) as stream:
                check_headers(stream,a+got,b)
                with temp.open("ab") as fd:
                    while got<b-a+1:
                        part=stream.read(min(BLOCK,b-a+1-got))
                        if not part:
                            break
                        fd.write(part)
                        got+=len(part)
        except (OSError,TimeoutError):
            if attempt:
                raise
        if got==b-a+1:
            temp.replace(path)
            return path
    raise ValueError("Incomplete official range")


def download(root):
    root.mkdir(parents=True,exist_ok=True,mode=0o700)
    prefix=root/"verified-prefix"
    length=prefix.stat().st_size if prefix.is_file() else 0
    all_ranges=ranges(SOUND_BYTES,CHUNK,length)
    final=root/"sound.tgz"
    if final.is_file():
        return pinned_download(final)
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        parts=list(pool.map(lambda t:fetch_range(root,t),all_ranges))
    incomplete=root/"assembled.partial"
    with incomplete.open("wb") as dst:
        for member in ([prefix] if length else [])+parts:
            with member.open("rb") as fd:
                shutil.copyfileobj(fd,dst,BLOCK)
    digest=pinned_download(incomplete)
    incomplete.replace(final)
    for member in ([prefix] if length else [])+parts:
        member.unlink()
    return digest


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("dir",type=Path)
    f=p.parse_args()
    try:
        print(json.dumps(dict(sound_archive_sha256=download(f.dir),source_bytes=SOUND_BYTES)))
    except Exception as exc:
        raise SystemExit(f"V39 source fetch failed ({type(exc).__name__})") from None
