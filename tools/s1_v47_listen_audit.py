"""Offline trisect of historical paired teacher and round14 Korean listening WAVs."""
import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np
from scipy.io import wavfile

RATE = 48000
PAIRS = tuple((r,t) for r in (1,2) for t in (1,2,3,4))
ARMS = ("teacher","round14")
OBSERVED_BYTES = {"ref02-text03-round14.wav":814124,"ref02-text01-teacher.wav":595244,
                  "ref01-text04-round14.wav":529964,"ref01-text02-round14.wav":529964}
FOCUS_HZ = (504,616)


def measure(pcm):
    # Keep original signal and level. Exclude a fixed .2 s at both edges.
    x=np.asarray(pcm)
    if x.dtype!=np.int16 or x.ndim!=1 or not 2*RATE<=x.size<=20*RATE:
        raise ValueError("Unexpected historical native WAV contract")
    x=x.astype(np.float64)/32768.
    x=x[RATE//5:-RATE//5]
    n=RATE*2//5
    step=n//2
    frames=np.lib.stride_tricks.sliding_window_view(x,n)[::step]
    ms=np.mean(frames**2,axis=1)
    anchor=float(np.quantile(ms,.75))
    if anchor<1.e-9:
        raise ValueError("No usable activity scale")
    low=ms<=anchor*10**(-24/10)
    window=np.hanning(n)
    freq=np.fft.rfftfreq(n,1/RATE)
    weights=(2/(n*np.sum(window**2)))
    power=np.abs(np.fft.rfft((frames-frames.mean(axis=1,keepdims=True))*window,axis=1))**2*weights
    def candidate(hz):
        delta=np.abs(freq-hz)
        main=power[:,delta<=5].mean(axis=1)
        flank=power[:,(delta>=25)&(delta<=60)].mean(axis=1)
        # Descriptive local line, clear of both a neighboring wide pedestal and the numerical floor.
        flag=(main>=max(anchor*10**(-55/10),1.e-18)) & (main>=10**(.8)*np.maximum(flank,1.e-18))
        persistent=flag & (np.r_[False,flag[:-1]] | np.r_[flag[1:],False])
        return int(np.count_nonzero(persistent)),int(np.count_nonzero(persistent&low))
    def band(lo,hi):
        return power[:,(freq>=lo)&(freq<hi)].sum(axis=1)
    hf=band(8000,16000)
    low_hf=float(10*np.log10(max(float(np.median(hf[low]))/anchor,1.e-18))) if low.sum()>=2 else None
    return {"seconds":len(pcm)/RATE,"interior_windows":len(frames),
            "low_energy_windows":int(low.sum()),"low_energy_hf_db":low_hf,
            "line_windows":{h:candidate(h) for h in FOCUS_HZ}}


def run(root):
    metrics={a:[] for a in ARMS}
    matched_sizes=0
    for r,t in PAIRS:
        for a in ARMS:
            name=f"ref{r:02}-text{t:02}-{a}.wav"
            slot=root/name
            if not slot.is_file() or not 0<slot.stat().st_size<2_100_000:
                raise ValueError("Missing or oversized historical waveform")
            if name in OBSERVED_BYTES:
                matched_sizes+=slot.stat().st_size==OBSERVED_BYTES[name]
            rate,x=wavfile.read(slot)
            if rate!=RATE:
                raise ValueError("Unexpected historical sample rate")
            metrics[a].append(measure(x))
    ref,other=[metrics[a] for a in ARMS]
    counts={}
    for hz in FOCUS_HZ:
        counts[hz]={}
        for i,name in enumerate(("all","low_energy")):
            # Use presence instead of raw frame totals (utterances can have different lengths).
            signs=Counter(int(y["line_windows"][hz][i]>0)-int(x["line_windows"][hz][i]>0)
                          for x,y in zip(ref,other))
            counts[hz][name]={"only_round14":signs[1],"both_or_neither":signs[0],"only_teacher":signs[-1],
                              "teacher_present":sum(x["line_windows"][hz][i]>0 for x in ref),
                              "round14_present":sum(y["line_windows"][hz][i]>0 for y in other)}
    diffs=[y["low_energy_hf_db"]-x["low_energy_hf_db"] for x,y in zip(ref,other)
           if x["low_energy_hf_db"] is not None and y["low_energy_hf_db"] is not None]
    return dict(status="completed",actual_pairs=len(PAIRS),independent_references=2,
                matching_review_file_sizes=matched_sizes,file_size_only_not_identity=True,
                duration_median_seconds={a:float(np.median([r["seconds"] for r in metrics[a]])) for a in ARMS},
                frames_are_not_pause_labels=True,listening_performed=False,
                persistent_line_presence=counts,quieter_window_hf_pairs=len(diffs),
                quieter_window_hf_round14_minus_teacher_db=(None if not diffs else
                [float(min(diffs)),float(np.median(diffs)),float(max(diffs))]))


if __name__=="__main__":
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument("folder",type=Path)
    opts=arg.parse_args()
    try:
        value=run(opts.folder)
    except Exception as e:
        raise SystemExit("Historical matched CPU audit failed ("+type(e).__name__+")") from None
    print(json.dumps(value,sort_keys=True,allow_nan=False))
