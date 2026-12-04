"""Inspect adult Seoul Corpus orthographic intervals; never reads speech audio."""
import argparse
from collections import defaultdict, Counter
from decimal import Decimal
from hashlib import file_digest
from io import BytesIO
import json
from pathlib import Path
import re
import tarfile
import unicodedata
from zipfile import ZipFile

SOURCE_SHA256 = "63c3f8ffa6976307a732689d6c5be7b2db4ec20f14bf276faf98c886add0d24b"
SOURCE_URL = "https://openslr.elda.org/resources/113/label.tgz"
SOURCE_LICENSE = "CC-BY-NC-2.0"
FILE = re.compile(r"(s[0-9]{2})([mf])([0-9]{2})([mf])([1-6])[.]TextGrid")
TIER = re.compile(r'^\s*name = "utt[.]ortho[.]"[^\S\r\n]*\r?$')
INTERVAL = re.compile(r'^\s*intervals\s*\[[0-9]+\]:[^\S\r\n]*\r?\n'
                      r'\s*xmin = (-?[0-9]+(?:[.][0-9]+)?(?:[eE][+-]?[0-9]+)?)\s*\r?\n'
                      r'\s*xmax = (-?[0-9]+(?:[.][0-9]+)?(?:[eE][+-]?[0-9]+)?)\s*\r?\n'
                      r'\s*text = "((?:[^"\r\n]|"")*)"[^\S\r\n]*\r?$',re.M)
MAX_ARCHIVE_BYTES = 65_000_000
MAX_GRID_BYTES = 13_000_000
MIN_TARGET = Decimal(".8")
MIN_REF = Decimal("3.2")
MAX_CLIP = Decimal("4.5")
TEXT = re.compile(r"[가-힣\s.,!?…]+")


def norm(s):
    return "".join(x for x in unicodedata.normalize("NFKC",s) if "가"<=x<="힣")


def orthographic_intervals(raw):
    tiers=re.split(r"(?m)^\s*item \[[0-9]+\]:\s*$",raw)
    orth=[s for s in tiers if any(TIER.fullmatch(l) for l in s.splitlines())]
    if len(orth)!=1:
        raise ValueError("Expected exactly one utterance orthography tier")
    tier=orth[0]
    count=re.search(r"(?m)^\s*intervals: size = ([0-9]+)\s*$",tier)
    chunks=re.split(r"(?m)(?=^[ \t]*intervals[ \t]*\[[0-9]+\]:)",tier)[1:]
    parsed=[INTERVAL.fullmatch(x.strip()) for x in chunks]
    if any(m is None for m in parsed):
        raise ValueError("Unexpected interval syntax")
    items=[m.groups() for m in parsed]
    if count is None or int(count[1])!=len(items):
        raise ValueError("Orthographic interval count mismatch")
    previous=Decimal(0)
    for begin,end,text in items:
        a,b=Decimal(begin),Decimal(end)
        if a<previous or b<=a:
            raise ValueError("Overlapping or invalid annotation interval")
        previous=b
        yield a,b,text.replace('""','"').strip()


def pool(archive, *, blocked=()):
    source=Path(archive)
    if not 0<source.stat().st_size<=MAX_ARCHIVE_BYTES:
        raise ValueError("Unexpected archive size")
    with source.open("rb") as f:
        if file_digest(f,"sha256").hexdigest()!=SOURCE_SHA256:
            raise ValueError("Seoul Corpus archive hash mismatch")
    block={norm(t) for t in blocked}
    rows, adult, younger, raw= [],set(),set(),0
    with tarfile.open(source,"r:gz") as tar:
        entries=[m for m in tar if m.isfile()]
        if len(entries)!=1 or entries[0].name!="label-TextGrid.zip" or entries[0].size>MAX_ARCHIVE_BYTES:
            raise ValueError("Unexpected outer archive member")
        with ZipFile(BytesIO(tar.extractfile(entries[0]).read())) as z:
            files=[(m,FILE.fullmatch(m.filename)) for m in z.infolist() if FILE.fullmatch(m.filename)]
            if len(files)!=240 or len({m.filename for m,_ in files})!=240:
                raise ValueError("Unexpected source recording count")
            for info, match in files:
                speaker, sex, age, experimenter, part=match.groups()
                if int(age)<20:
                    younger.add(speaker)
                    continue  # Do not parse or retain minor speech text.
                adult.add(speaker)
                if info.file_size>MAX_GRID_BYTES:
                    raise ValueError("Oversized TextGrid")
                s=z.read(info).decode("utf-16")
                for a,b,text in orthographic_intervals(s):
                    raw+=1
                    dur,n=b-a,norm(text)
                    if MIN_TARGET<=dur<=MAX_CLIP and 3<=len(n)<=24 and n not in block and TEXT.fullmatch(text):
                        rows.append(dict(speaker=speaker,part=int(part),start=str(a),stop=str(b),text=text,
                                         norm=n,seconds=float(dur),source=info.filename[:-9]))
    if adult & younger or len(adult|younger)!=40:
        raise ValueError("Unexpected corpus speaker IDs")
    return rows, dict(adult_speakers=len(adult),younger_speakers_excluded=len(younger),
                      adult_intervals_scanned=raw,recording_files=240)


def summary(rows, inventory):
    groups=defaultdict(list)
    for row in rows:
        groups[row["speaker"]].append(row)
    ref_rows=sum(r["seconds"]>=float(MIN_REF) for r in rows)
    ref_speakers=0
    triple_speakers=0
    for utterances in groups.values():
        refs=[r for r in utterances if r["seconds"]>=float(MIN_REF)]
        ref_speakers+=bool(refs)
        # Three segments, with independent times and three different transcripts.
        # Prefer distinct interview blocks for target and both references.
        found=False
        for i,a in enumerate(refs):
            for b in refs[i+1:]:
                if (a["part"]==b["part"] or a["norm"]==b["norm"] or
                        abs(a["seconds"]-b["seconds"])>1.):
                    continue
                if any(t["part"] not in (a["part"],b["part"]) and
                       t["norm"] not in (a["norm"],b["norm"]) for t in utterances):
                    found=True
                    break
            if found:
                break
        triple_speakers+=found
    return dict(**inventory, corpus="OpenSLR 113 / Seoul Corpus", license=SOURCE_LICENSE,
                label_archive_sha256=SOURCE_SHA256, eligible_metadata_rows=len(rows),
                metadata_reference_rows=ref_rows, metadata_reference_speakers=ref_speakers,
                metadata_speakers_with_disjoint_block_triples=triple_speakers,
                metadata_only=True, audio_checked=False, private_exclusions_applied=False,
                training_performed=False, synthesis_performed=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path)
    a=p.parse_args()
    try:
        print(json.dumps(summary(*pool(a.archive)),sort_keys=True,allow_nan=False))
    except Exception as exc:
        raise SystemExit(f"V39 source survey failed ({type(exc).__name__})") from None
