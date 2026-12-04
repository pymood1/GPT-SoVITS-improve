"""Locked 10-seed paired V1 release evaluation, transcript-free aggregate."""
import hashlib
import json
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import numpy as np

RELEASE="530c5feff4ac39c30b2da30bf7298f1e77b3060b"
BUNDLE="V5dev-practical-private.zip"
BUNDLE_KERNEL="gpt-sovits-research-45733209444"
BUNDLE_BYTES=234376105
S2_FILE="SoVITS-v5dev-r32-075.pth"
S1_FILE="GPT-s1v3.ckpt"
CASE_COUNT=4
SEEDS=(2027, 5003, 8699, 13997, 18313, 22531, 27409, 31793, 40709, 60497)
MODELS=("stock","v1")
ARMS=("raw",)+tuple(f"{m}_{s}" for s in SEEDS for m in MODELS)


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def extract_release_s2(root, dest, stock_s1_sha, *, exact_size=BUNDLE_BYTES):
    # Only read the released manifest and S2 bytes; never extract private reference audio.
    mounts=[p for p in Path(root).rglob(BUNDLE) if BUNDLE_KERNEL in p.parts]
    if len(mounts)!=1 or mounts[0].stat().st_size!=exact_size:
        raise ValueError("Original V1 bundle missing, ambiguous or size mismatch")
    with ZipFile(mounts[0]) as z:
        def one(name, cap):
            entries=[x for x in z.infolist() if PurePosixPath(x.filename).name==name]
            if len(entries)!=1 or not 0<entries[0].file_size<=cap:
                raise ValueError("Unexpected V1 archive member")
            return entries[0]
        meta=json.loads(z.read(one("manifest.json",64*1024)))
        if (meta.get("git_commit")!=RELEASE or meta.get("version")!="v5dev"
                or meta.get("default_mean") is not False or meta.get("sha256",{}).get(S1_FILE)!=stock_s1_sha):
            raise ValueError("V1 runtime or shared stock S1 mismatch")
        item=one(S2_FILE,512*1024*1024)
        import shutil
        with z.open(item) as source, Path(dest).open("xb") as target:
            shutil.copyfileobj(source,target)
    w=sha(dest)
    if w!=meta["sha256"].get(S2_FILE):
        raise ValueError("V1 S2 checksum mismatch")
    return {"v1_s2_sha256":w,"v1_zip_sha256":sha(mounts[0]),"release_revision":RELEASE}


NATIVE_SR = 48000
FRAGMENT_SECONDS = .3


def unpack_native(chunks, phase):
    phase["phase"] = "native_chunk_count"
    if len(chunks) != 1:
        raise ValueError("Expected one native waveform")
    sr, pcm = chunks[0]
    phase["phase"] = "native_pcm_format"
    x = np.asarray(pcm)
    if sr != NATIVE_SR or x.dtype != np.int16 or x.ndim != 1:
        raise ValueError("Expected native mono PCM16 v5dev")
    pad = int(sr * FRAGMENT_SECONDS)
    phase["phase"] = "native_duration"
    # Match scorer eligibility on the unpadded output, including short generations.
    if not sr // 10 <= x.size - pad <= 30 * sr:
        raise ValueError("Waveform duration outside scorer bounds")
    phase["phase"] = "native_padding"
    if np.any(x[-pad:] != 0):
        raise ValueError("Expected the exact native appended zeros")
    y = x[:-pad].astype(np.float64) / 32768.
    phase["phase"] = "native_silence"
    if np.sqrt(np.mean(y*y)) < 1.e-4:
        raise ValueError("Silent output")
    return y, sr


def compare_recognizer(s):
    arms=s["arms"]
    if set(arms)!=set(ARMS) or any(n!=CASE_COUNT for n in s["coverage"].values()):
        raise ValueError("Incomplete paired seed scoring")
    counts=s["reference_counts"]
    per=[]
    for seed in SEEDS:
        a,b=(f"{m}_{seed}" for m in MODELS)
        p=s["pairs"][f"{a}_to_{b}"]
        per.append({"seed":seed,"stock_cer":arms[a]["micro_cer"],"v1_cer":arms[b]["micro_cer"],
                    "gain_pairs":p["improved"],"tie_pairs":p["tied"],"loss_pairs":p["worsened"]})
    denominator=sum(counts.values())*len(SEEDS)
    return {"per_seed":per,
            "pooled_counts":{m:[round(sum(arms[f"{m}_{i}"]["micro_cer"] for i in SEEDS)
                                      *sum(counts.values())),denominator] for m in MODELS},
            "worst_seed_p90":{m:max(arms[f"{m}_{i}"]["p90_cer"] for i in SEEDS) for m in MODELS},
            "severe_total":{m:sum(arms[f"{m}_{i}"]["catastrophic"] for i in SEEDS) for m in MODELS},
            "raw_control_cer":arms["raw"]["micro_cer"]}


def summarize(scoring, diagnostic):
    if scoring["cross_asr_denominator_mismatches"]!=0:
        raise ValueError("ASR reference denominators disagree")
    if len(diagnostic)!=2*CASE_COUNT*len(SEEDS):
        raise ValueError("Incomplete native timing/technical data")
    sp=scoring["speaker"]["means_by_arm"]
    summary={"asr":{k:compare_recognizer(v) for k,v in scoring["recognizers"].items()},
             "speaker_cosine_mean":{m:float(np.mean([sp[f"{m}_{i}"] for i in SEEDS])) for m in MODELS},
             "technical":{}}
    for m in MODELS:
        a=[x for x in diagnostic if x["model"]==m]
        if len(a)!=CASE_COUNT*len(SEEDS) or len({(x["case"],x["seed"]) for x in a})!=len(a):
            raise ValueError("Incomplete technical arm coverage")
        metrics={}
        for key in ("seconds_render","real_time_factor","clipped_fraction","edge_hf_p90_db"):
            ar=[x[key] for x in a]
            if not all(np.isfinite(x) for x in ar):
                raise ValueError("Invalid technical score")
            metrics[key]=dict(p50=float(np.quantile(ar,.5)),p90=float(np.quantile(ar,.9)))
        summary["technical"][m]=metrics
    return summary
