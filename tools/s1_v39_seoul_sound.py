"""Bounded provenance and FLAC member census for the Seoul Corpus archive."""
import argparse
from contextlib import contextmanager
from hashlib import file_digest
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import tarfile
from tempfile import TemporaryDirectory
from zipfile import ZipFile

SOUND_URL = "https://openslr.elda.org/resources/113/sound.tgz"
SOUND_ETAG = '"9a5ebdaa-5c83fc90b2940"'
SOUND_BYTES = 2_589_900_202
ZIP_MEMBER = "sound-flac.zip"
FLAC = re.compile(r"(s[0-9]{2})([mf])([0-9]{2})([mf])([1-6])[.]flac", re.I)
MAX_FLAC = 40_000_000
BUFFER = 2**20


def pinned_download(path):
    """Check exact transfer length and calculate provenance digest without decoding."""
    source=Path(path)
    if source.stat().st_size!=SOUND_BYTES:
        raise ValueError("Unexpected official sound archive length")
    with source.open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


@contextmanager
def inner_zip(path):
    """Stream exactly one inner ZIP to temporary storage; never extract a tree."""
    with TemporaryDirectory(prefix="seoul-native-audio-") as temp:
        inner=Path(temp)/ZIP_MEMBER
        with tarfile.open(path, "r|gz") as tar:
            member=tar.next()
            if (member is None or member.name!=ZIP_MEMBER or not member.isfile()
                    or not 0<member.size<=SOUND_BYTES+BUFFER):
                raise ValueError("Unexpected official sound archive shape")
            stream=tar.extractfile(member)
            if stream is None:
                raise ValueError("Unreadable official sound archive member")
            with stream,inner.open("xb") as dest:
                shutil.copyfileobj(stream,dest,BUFFER)
            if inner.stat().st_size!=member.size or tar.next() is not None:
                raise ValueError("Unexpected audio ZIP count or byte length")
        with ZipFile(inner) as z:
            yield z


def catalog(z):
    """Return private adult member handles plus aggregate counts, no audio reads."""
    adult, all_rows, subjects = {},set(),{}
    for info in z.infolist():
        p=PurePosixPath(info.filename)
        if info.is_dir() or "__MACOSX" in p.parts or p.name.startswith("._") or p.suffix.lower()!=".flac":
            continue
        m=FLAC.fullmatch(p.name)
        if (m is None or p.is_absolute() or ".." in p.parts or info.flag_bits & 1
                or not 0<info.file_size<=MAX_FLAC):
            raise ValueError("Unexpected FLAC member metadata")
        speaker,sex,age,interviewer,part=m.groups()
        key=p.stem.lower()
        if key in all_rows:
            raise ValueError("Duplicated FLAC block")
        all_rows.add(key)
        previous=subjects.setdefault(speaker.lower(),(int(age),sex.lower()))
        if previous!=(int(age),sex.lower()):
            raise ValueError("Inconsistent source speaker metadata")
        if int(age)>=20:
            adult[key]=info
    return adult,dict(recording_blocks=len(all_rows),adult_recording_blocks=len(adult),
                     adult_speakers=sum(age>=20 for age,_ in subjects.values()),
                     younger_speakers_excluded=sum(age<20 for age,_ in subjects.values()))


def witness(path):
    archive_sha=pinned_download(path)
    with inner_zip(path) as z:
        _,counts=catalog(z)
        if counts != dict(recording_blocks=240,adult_recording_blocks=180,adult_speakers=30,
                          younger_speakers_excluded=10):
            raise ValueError("Sound archive count mismatch")
    return dict(**counts,sound_archive_sha256=archive_sha,container_witnessed=True,
                audio_decoded=False,training_performed=False,synthesis_performed=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path)
    a=p.parse_args()
    try:
        print(json.dumps(witness(a.archive),sort_keys=True,allow_nan=False))
    except Exception as exc:
        raise SystemExit(f"V39 sound provenance failed ({type(exc).__name__})") from None
