"""Research-only time-resolution check for local pitch measurements."""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np
from scipy.io import wavfile

from tools.s1_pitch_wav import NATIVE_SR, compare_wavs

DURATIONS_MS = (30, 60, 120, 240)
DEPTHS_ST = (0.75, 1.5, 3.)
PHASES = (0., 1.2, 2.4)
CENTER_SECONDS = 1.5
WINDOWS = dict(before=(126, 134), dip=(146, 154), after=(169, 177))
DETECTION_ST = .5


def envelope(t, duration_ms):
    """Plateau with smooth edges, plateau duration excludes ramps."""
    half = duration_ms / 2000.
    delta = np.abs(t - CENTER_SECONDS)
    edge = np.clip((delta - half) / .012, 0., 1.)
    return (1. + np.cos(np.pi * edge)) * .5


def make_pcm(depth_st, duration_ms, initial_phase):
    t = np.arange(3*NATIVE_SR) / NATIVE_SR
    f0 = 120. * np.exp2(-depth_st * envelope(t, duration_ms) / 12.)
    phase = 2 * np.pi * np.cumsum(f0) / NATIVE_SR + initial_phase
    x = .46 * np.sin(phase)
    for harmonic in range(2, 11):
        # Fixed timing landmarks via amplitude, not additive frequency shifts.
        a = .038 + .032 * np.cos(2*np.pi*(.43+.19*harmonic)*t + harmonic)
        x += a * np.sin(harmonic*phase + harmonic)
    x *= np.clip(np.minimum(t, 3-t)*30., 0., 1.)
    return np.rint(x * 20000.).astype(np.int16)


def measure(depths=DEPTHS_ST, durations=DURATIONS_MS, phases=PHASES):
    rows = {(depth, duration): {"supported": 0, "detected": 0, "estimate_st": []}
            for depth in depths for duration in durations}
    baseline = {"attempted": 0, "supported": 0, "false_deltas": 0}
    with tempfile.TemporaryDirectory(prefix="pitch-resolution-") as tmp:
        path, ref = Path(tmp)/"candidate.wav", Path(tmp)/"reference.wav"
        for phase in phases:
            control = make_pcm(0., 120, phase)
            wavfile.write(ref, NATIVE_SR, np.pad(control, (NATIVE_SR//10, 0)))
            wavfile.write(path, NATIVE_SR, control)
            null = compare_wavs(path, ref, WINDOWS)
            baseline["attempted"] += 1
            if null["status"] == "supported":
                baseline["supported"] += 1
                baseline["false_deltas"] += abs(null["excess_dip_semitones"]) >= DETECTION_ST
            for (depth, duration), row in rows.items():
                wavfile.write(path, NATIVE_SR, make_pcm(depth, duration, phase))
                out = compare_wavs(path, ref, WINDOWS)
                if out["status"] == "supported":
                    value = out["excess_dip_semitones"]
                    row["supported"] += 1
                    row["detected"] += value <= -DETECTION_ST
                    row["estimate_st"].append(value)
    return dict(control=baseline, synthetic_only=True,
                plateau_excludes_ramp_ms=12, threshold_semitones=DETECTION_ST,
                conditions=[dict(plateau_ms=dur, input_depth_st=depth, attempted=len(phases),
                                 supported=v["supported"], detected=v["detected"],
                                 measured_median_st=round(float(np.median(v["estimate_st"])),3)
                                 if v["estimate_st"] else None)
                            for (depth,dur),v in rows.items()])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.parse_args()
    print(json.dumps(measure(), allow_nan=False, sort_keys=True))
