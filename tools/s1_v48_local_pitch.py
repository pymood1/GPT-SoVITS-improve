"""Compare one reported pitch bend with archived same-text, same-reference teacher."""
import argparse
import json
from pathlib import Path
import sys
import librosa
import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly, find_peaks

SR=16000
HOP=160
ARMS={"candidate":"ref02-text03-round14.wav","teacher":"ref02-text03-teacher.wav"}


def read(path):
    sr,pcm=wavfile.read(path)
    if sr!=48000 or pcm.dtype!=np.int16 or pcm.ndim!=1 or not 2*sr<len(pcm)<20*sr:
        raise ValueError("Unexpected archived PCM")
    return resample_poly(pcm.astype(np.float32)/32768.,1,3)


def features(x):
    coeff=librosa.feature.mfcc(y=x,sr=SR,n_mfcc=14,n_fft=512,hop_length=HOP,n_mels=40)[1:]
    return coeff / np.maximum(np.linalg.norm(coeff,axis=0,keepdims=True),1.e-6)


def align(x,y):
    X,Y=features(x),features(y)
    costs=np.clip(1-X.T@Y,0,2)
    _,path=librosa.sequence.dtw(C=costs,global_constraints=True,band_rad=.28)
    path=path[::-1]
    ix=np.arange(190,231)
    map_ix=[np.unique(path[path[:,0]==i,1]) for i in ix]
    if any(not len(z) for z in map_ix):
        return None
    mid=np.array([int(np.median(z)) for z in map_ix])
    duration=(mid[-1]-mid[0])*HOP/SR
    distances=costs[ix,mid]
    if not .22<=duration<=.67 or np.median(distances)>.28 or np.quantile(distances,.9)>.55:
        return None
    return mid, float(np.median(distances))


def pitch(x,centre):
    n=round(centre*SR)
    y=x[n-400:n+400].astype(float,copy=True)
    if len(y)!=800:
        return None
    y-=y.mean()
    ac=np.correlate(y,y,"full")[799:]
    ac/=max(ac[0],1.e-12)
    peaks=find_peaks(ac[35:270])[0]+35
    if not len(peaks):
        return None
    peak=max(peaks,key=lambda i:ac[i])
    return float(SR/peak) if ac[peak]>=.45 else None


def bend(x,times):
    out={}
    for key,ts in times.items():
        tracks=[pitch(x,t) for t in ts]
        tracks=[v for v in tracks if v is not None]
        if len(tracks)<len(ts)*.60:
            return None
        out[key]=round(float(np.median(tracks)),2)
    out["dip_semitones"]=round(12*np.log2(out["dip"]/out["before"]),2)
    return out


def run(root):
    x,y=(read(root/ARMS[k]) for k in ("candidate","teacher"))
    frames={"before":np.arange(198,205),"dip":np.arange(209,214),"after":np.arange(214,219)}
    out=dict(status="completed",same_archived_target_reference_seed=True,
             candidate_matches_uploaded_size=(root/ARMS["candidate"]).stat().st_size==814124,
             listening_performed=False)
    out["candidate"]=bend(x,{k:a/100 for k,a in frames.items()})
    cue=align(x,y)
    out["teacher_alignment_supported"]=cue is not None
    if cue is not None:
        mid,dist=cue
        out["teacher_local_alignment_cost"]=round(dist,3)
        out["teacher"]=bend(y,{k:mid[a-190]/100 for k,a in frames.items()})
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    args=p.parse_args()
    try:
        print(json.dumps(run(args.folder),sort_keys=True,allow_nan=False))
    except Exception as e:
        raise SystemExit("V48 paired pitch analysis failed ("+type(e).__name__+")") from None
