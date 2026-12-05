"""Select and measure a bounded adult Seoul Corpus segment pool before scoring."""
from collections import defaultdict
from decimal import Decimal
from hashlib import sha256
from math import gcd
import io
import json
from pathlib import PurePosixPath

from tools.s1_v39_seoul_sound import FLAC, MAX_FLAC

SEED = 20261206
MANIFEST_DURATION = (0.8, 4.5)
REFERENCE_DURATION = (3.2, 4.5)
SLOTS = 2


def key(*parts):
    return sha256(json.dumps((SEED,*parts),separators=(",",":")).encode()).hexdigest()


def id_for(r):
    return key(r["source"],r["start"],r["stop"])


def bounded_plan(rows):
    """Two distinct-text reference candidates and two other targets per block."""
    groups=defaultdict(list)
    ids=set()
    for r in rows:
        match=FLAC.fullmatch(r["source"]+".flac")
        i=id_for(r)
        if (match is None or int(match.group(3))<20 or match.group(1)!=r["speaker"]
                or int(match.group(5))!=r["part"] or i in ids):
            raise ValueError("Invalid adult candidate recording identity")
        ids.add(i)
        groups[r["speaker"],r["part"]].append(r)
    selected=[]
    for _,items in sorted(groups.items()):
        used=set()
        refs=sorted((r for r in items if REFERENCE_DURATION[0]<=r["seconds"]<=REFERENCE_DURATION[1]),
                    key=lambda r:key("reference",id_for(r)))
        targets=sorted(items,key=lambda r:key("target",id_for(r)))
        for role,xs in (("reference",refs),("target",targets)):
            count=0
            for r in xs:
                if r["norm"] in used:
                    continue
                used.add(r["norm"])
                selected.append(dict(r,id=id_for(r),pool_role=role))
                count+=1
                if count==SLOTS:
                    break
    return selected


def to_slice(begin,end,sample_rate,total_frames):
    a=Decimal(begin)*sample_rate
    b=Decimal(end)*sample_rate
    if not a.is_finite() or not b.is_finite() or a<0 or b<=a or b>total_frames:
        raise ValueError("Transcript interval is out of recording bounds")
    lo,hi=round(a),round(b)
    if not 0<=lo<hi<=total_frames:
        raise ValueError("Empty or invalid PCM interval")
    return lo,hi


def measure_windows(z, adult_catalog, candidates, *, on_clip=None):
    """Only decode bounded adult segments in memory; output private observations."""
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly
    groups=defaultdict(list)
    rejected=defaultdict(int)
    for r in candidates:
        if r["source"].lower() not in adult_catalog:
            raise ValueError("Missing eligible adult FLAC")
        groups[r["source"].lower()].append(r)
    observed=[]
    for source,rows in sorted(groups.items()):
        info=adult_catalog[source]
        m=FLAC.fullmatch(PurePosixPath(info.filename).name)
        if m is None or int(m.group(3))<20 or not 0<info.file_size<=MAX_FLAC:
            raise ValueError("Adult catalog guard failed")
        data=z.read(info)
        with sf.SoundFile(io.BytesIO(data),"r") as f:
            if f.format!="FLAC" or f.channels!=1 or not 16000<=f.samplerate<=96000:
                raise ValueError("Unexpected FLAC stream metadata")
            original_sr=f.samplerate
            g=gcd(original_sr,16000)
            for r in rows:
                try:
                    start,stop=to_slice(r["start"],r["stop"],original_sr,f.frames)
                except ValueError:
                    rejected["interval_bounds"]+=1
                    continue
                f.seek(start)
                y=f.read(stop-start,dtype="float32")
                rms=float(np.sqrt(np.mean(y.astype("float64")**2))) if len(y) else 0.
                if len(y)!=stop-start or not np.isfinite(y).all() or rms < 10**(-45/20):
                    rejected["quiet_or_invalid"]+=1
                    continue
                if np.mean(np.abs(y)>=.999)>.01:
                    rejected["clipped"]+=1
                    continue
                measured=(stop-start)/original_sr
                if abs(measured-r["seconds"])>.02:
                    rejected["annotated_duration"]+=1
                    continue
                pcm16k=resample_poly(y,16000//g,original_sr//g).astype("<f4",copy=False)
                observation=dict(r,speaker_id=r["speaker"],decoded_seconds=measured,
                                 pcm_sha256=sha256(pcm16k.tobytes()).hexdigest())
                if on_clip is not None:
                    on_clip(observation,y,original_sr)
                observed.append(observation)
    return observed,dict(rejected)


def choose_pairs(observed, *, forbidden_pcm=(), forbidden_norm=(), limit=8):
    """Private outcome-blind panel; original V37 +0.10 coverage threshold."""
    from fractions import Fraction
    from tools.s1_v37_feasibility import coverage

    if type(limit) is not int or limit!=8:
        raise ValueError("Require exactly eight independent adult units")
    groups=defaultdict(list)
    for r in observed:
        if r["pcm_sha256"] not in forbidden_pcm and r["norm"] not in forbidden_norm:
            groups[r["speaker_id"]].append(r)
    selected=[]
    used_text,used_audio=set(),set()

    def unique(*rows):
        return (len({r["norm"] for r in rows})==len(rows)
                and len({r["pcm_sha256"] for r in rows})==len(rows)
                and len({r["part"] for r in rows})==len(rows))

    def unused(r):
        return r["norm"] not in used_text and r["pcm_sha256"] not in used_audio

    for speaker,rows in sorted(groups.items(),key=lambda item:key("speaker",item[0])):
        refs=[r for r in rows if r["pool_role"]=="reference" and
              3.05<=r["decoded_seconds"]<=4.75 and unused(r)]
        targets=sorted((r for r in rows if r["pool_role"]=="target" and unused(r)),
                       key=lambda r:key("target",r["id"]))
        for t in targets:
            eligible=[x for x in refs if unique(t,x)]
            if len(eligible)<2:
                continue
            base=min(eligible,key=lambda r:key("baseline",t["id"],r["id"]))
            variants=[r for r in eligible if unique(t,base,r)
                      and abs(base["decoded_seconds"]-r["decoded_seconds"])<=1.]
            if not variants:
                continue
            phon=lambda r: coverage(t["phone_ids"],r["phone_ids"])
            high=min(variants,key=lambda r:(-phon(r),key("tie",r["id"])))
            if phon(high)-phon(base) < Fraction(1,10):
                continue
            used_text.update(r["norm"] for r in (t,base,high))
            used_audio.update(r["pcm_sha256"] for r in (t,base,high))
            selected.append(dict(case_id=f"v39-{len(selected)+1:02d}",target_id=t["id"],
                                 baseline_id=base["id"],higher_overlap_id=high["id"],
                                 render_seed=SEED+len(selected)+1))
            break
        if len(selected)==limit:
            break
    return dict(cases=selected, eligible=len(selected)==limit, manifest_sha256=key(selected))
