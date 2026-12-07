"""Same-clip perturbation replay with a preselected active dropout interval."""
import json
import sys

import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, sosfiltfilt

from s1_v40_floor import SR, measure


def intervals(ranges, size):
    mask = np.zeros(size, dtype=bool)
    for start, stop in ranges:
        a, b = round(start * SR), round(stop * SR)
        if not 0 <= a < b <= size:
            raise ValueError("Interval outside original clip")
        mask[a:b] = True
    return mask


def replay(path, a_ranges, q_ranges, drop, *, seed=407):
    rate, pcm = wavfile.read(path)
    if rate != SR or pcm.dtype != np.int16 or pcm.ndim != 1:
        raise ValueError("Expected original 48 kHz mono PCM16, no resampling")
    x = pcm.astype(np.float64) / 32768.
    active = intervals(a_ranges, x.size)
    quiet = intervals(q_ranges, x.size)
    removed = intervals([drop], x.size)
    if np.any(removed & ~active):
        raise ValueError("Dropout must be wholly in a preselected active region")
    base = measure(x, active, quiet)
    noise = np.random.default_rng(seed).normal(size=x.size)
    noise = sosfiltfilt(butter(6, [2400, 14000], btype="bandpass", fs=SR, output="sos"), noise)
    noise *= np.sqrt(np.mean(x[active]**2) / np.mean(noise[active]**2))
    low = sosfiltfilt(butter(10, 6200, fs=SR, output="sos"), x)
    cut = x.copy()
    cut[removed] = 0
    variants = {"gain": .31*x, "lowpass": low, "drop": cut}
    variants.update({f"hiss_{snr}": x + noise * 10**(-snr/20) for snr in (48, 42, 36)})
    delta = {}
    for name, signal in variants.items():
        scored = measure(signal, active, quiet)
        delta[name] = {key: scored[key] - base[key] for key in base
                       if not key.endswith("_frames")}
    return {"reference": base, "deltas": delta}


if __name__ == "__main__":
    specs = json.load(open(sys.argv[1], encoding="utf-8"))
    print(json.dumps({key: replay(**spec) for key, spec in specs.items()}, allow_nan=False))
