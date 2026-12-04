"""CPU input preflight for opposite-polarity v5dev acoustic reference tags."""
import numpy as np
from scipy.signal import welch
from tools.s1_v43_reference_tag import TAGS, SUPPORT_SECONDS, _mono

# Same bounded dose for every fixed case and both probe frequencies.
DOSE_LADDER_DB = (-24., -21., -18.)
INPUT_MIN_DB = 3.0
WRONG_DRIFT_DB = 0.05
NATIVE_MIN_RATIO = 5.0


def polarity_pair(clean, sr, tag, dose):
    x = _mono(clean, sr)
    if tag not in TAGS or dose not in DOSE_LADDER_DB:
        raise ValueError("Unregistered probe")
    n = round(sr*.040)
    ramp = np.sin(np.linspace(0, np.pi/2, n, endpoint=False))**2
    mark = np.sin(2*np.pi*tag*np.arange(x.size)/sr)
    mark[:n] *= ramp
    mark[-n:] *= ramp[::-1]
    level = np.sqrt(np.mean(x*x))
    if level < 1.e-5:
        raise ValueError("Reference RMS too low")
    mark *= level * 10**(dose/20.) / np.sqrt(np.mean(mark*mark))
    arms = x+mark, x-mark
    if max(float(np.max(np.abs(y))) for y in arms) > 1.0:
        return None
    return arms


def powers(x, sr):
    n = round(SUPPORT_SECONDS*sr)
    f,p = welch(x, sr, nperseg=n, noverlap=n//2, detrend="constant")
    return {t: np.array([p[np.abs(f-t)<=4].mean(),
                         p[(np.abs(f-t)>=16)&(np.abs(f-t)<=48)].mean()]) for t in TAGS}


def contrast(value, baseline):
    ratio = lambda a: max(a[0],1.e-20) / max(a[1],1.e-20)
    return float(10*np.log10(ratio(value)/ratio(baseline)))


def evaluate_case(clean, sr, dose, frontend, mel_bins):
    """Frontend is exact CPU acoustic ref-mel path; last axis is time, first mel."""
    x = _mono(clean, sr)
    pair = {t:polarity_pair(x,sr,t,dose) for t in TAGS}
    if any(a is None for a in pair.values()):
        return {"pass":False,"reason":"headroom"}
    p0 = powers(x,sr)
    pm = {}
    for t, (plus, minus) in pair.items():
        p1, p2 = powers(plus,sr), powers(minus,sr)
        pm[t] = {k:(p1[k]+p2[k])/2. for k in TAGS}
    base = np.asarray(frontend(x,sr),float)
    measured = {t:tuple(np.asarray(frontend(a,sr),float) for a in pair[t]) for t in TAGS}
    if (base.ndim!=2 or not np.isfinite(base).all() or
            any(a.shape!=base.shape or not np.isfinite(a).all()
                for xs in measured.values() for a in xs)):
        raise ValueError("Invalid native mel feature alignment")
    checks=[]
    for own,other in (TAGS,TAGS[::-1]):
        idx=np.asarray(mel_bins[own],int)
        if idx.ndim!=1 or not idx.size or np.any(idx<0) or np.any(idx>=len(base)):
            raise ValueError("Invalid locked tag bin mapping")
        own_vs_clean=contrast(pm[own][own],p0[own])
        wrong_vs_clean=contrast(pm[other][own],p0[own])
        own_vs_wrong=contrast(pm[own][own],pm[other][own])
        changes=lambda t: float(np.mean([np.mean(np.abs(a[idx]-base[idx])) for a in measured[t]]))
        own_mel,wrong_mel=changes(own),changes(other)
        checks.append(own_vs_clean>=INPUT_MIN_DB and own_vs_wrong>=INPUT_MIN_DB
                      and abs(wrong_vs_clean)<=WRONG_DRIFT_DB
                      and own_mel>1.e-6 and own_mel>=NATIVE_MIN_RATIO*wrong_mel)
    ok=all(checks)
    return {"pass":ok,"reason":"pass" if ok else "detectability"}


def choose_dose(cases, frontend, mel_bins):
    """Only accept all four prelocked cases at smallest common dose; do not expose clip details."""
    if len(cases)!=4:
        raise ValueError("Expected four fixed cases")
    events=[]
    for dose in DOSE_LADDER_DB:
        rows=[evaluate_case(x,sr,dose,frontend,mel_bins) for x,sr in cases]
        n=sum(row["pass"] for row in rows)
        events.append({"db":dose,"passed_cases":n,"headroom_failures":sum(row["reason"]=="headroom" for row in rows)})
        if n==4:
            return {"selected_db":dose,"trials":events}
    return {"selected_db":None,"trials":events}
