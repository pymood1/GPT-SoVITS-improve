"""Frequency-specific tag control for one acoustic-reference conditioning path."""
import numpy as np
from scipy.signal import welch

TAGS = (504, 616)
REL_DB = -24.0
SUPPORT_SECONDS = .250


def _mono(x, sr):
    x = np.asarray(x)
    if (type(sr) is not int or not 16000 <= sr <= 48000 or x.ndim != 1
            or not sr <= x.size <= 30*sr or not np.isfinite(x).all()
            or np.max(np.abs(x)) > 1.0):
        raise ValueError("Expected finite native mono float audio, 1–30 s")
    return x.astype(np.float64)


def tagged_reference(x, sr, freq):
    """Fixed-phase sinusoid tapered at both edges; no resample/normalization."""
    x = _mono(x, sr)
    if freq not in TAGS:
        raise ValueError("Bad predeclared tag")
    n = round(sr*.040)
    ramp = np.sin(np.linspace(0, np.pi/2, n, endpoint=False))**2
    weight = np.ones_like(x)
    weight[:n], weight[-n:] = ramp, ramp[::-1]
    marker = np.sin(2*np.pi*freq*np.arange(x.size)/sr) * weight
    rms = np.sqrt(np.mean(x*x))
    if rms < 1e-5:
        raise ValueError("No reliable reference RMS")
    marker *= rms * 10**(REL_DB/20.) / np.sqrt(np.mean(marker*marker))
    y = x + marker
    if np.max(np.abs(y)) > 1.0:
        raise ValueError("Reference lacks headroom; do not clip or renormalize arms")
    return y


def spectral_lines(x, sr):
    x = _mono(x, sr)
    window = round(SUPPORT_SECONDS*sr)
    freq, psd = welch(x,sr,nperseg=window,noverlap=window//2,detrend="constant")
    out={}
    for tag in TAGS:
        d = np.abs(freq-tag)
        here = psd[d<=4].mean()
        sides = psd[(d>=16)&(d<=48)].mean()
        out[tag]=10*float(np.log10(max(here,1e-20)/max(sides,1e-20)))
    return out


def diagonal_control(waves, sr):
    """Contrast expected frequency with wrong-tag arm; not perceptual noise."""
    if set(waves) != {"clean", *TAGS} or len({len(w) for w in waves.values()}) != 1:
        raise ValueError("Need complete equal-length matched tone arms")
    lines={k:spectral_lines(w,sr) for k,w in waves.items()}
    diag={}
    for tag, other in (TAGS, TAGS[::-1]):
        diag[tag] = {"own_vs_clean":lines[tag][tag]-lines["clean"][tag],
                     "wrong_vs_clean":lines[other][tag]-lines["clean"][tag],
                     "own_vs_wrong":lines[tag][tag]-lines[other][tag]}
    return diag
