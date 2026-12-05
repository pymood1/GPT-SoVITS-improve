"""Offline neutral perturbation audit for the guarded pitch scorer.

Pass only rights-cleared research WAVs. The output has aggregate counts,
not per-utterance scores, paths, waveforms, or transcripts.
"""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

from tools.s1_pitch_wav import HOP, NATIVE_SR, _frame_results, compare_wavs

PRESPECIFIED_CENTERS = (.3, .5, .7)
FALSE_DELTA_SEMITONES = .5
DELAY_SAMPLES = NATIVE_SR // 10
ARMS = ("identity", "gain", "delay")
POLICIES = ("fixed", "source-voiced")
SEARCH_FRAMES = 25


def _load(path):
    rate, pcm = wavfile.read(path, mmap=True)
    if (rate not in (16000, NATIVE_SR) or pcm.dtype != np.int16 or pcm.ndim != 1
            or not 3 * rate <= len(pcm) <= 14 * rate or not np.any(pcm)):
        raise ValueError("expected 3-14 s of non-silent mono PCM16")
    if rate == NATIVE_SR:
        return np.array(pcm)
    up = resample_poly(pcm.astype(np.float64), 3, 1)
    if np.any((up < -32768.) | (up > 32767.)):
        # Identical conservative attenuation in every arm; don't clip.
        up *= 32767. / float(np.max(np.abs(up)))
    return np.rint(up).astype(np.int16)


def _trio(center):
    return dict(before=(center-13, center-5), dip=(center-4, center+4),
                after=(center+5, center+13))


def _centers(samples):
    return [round(samples * frac / (NATIVE_SR / 100)) for frac in PRESPECIFIED_CENTERS]


def _windows(samples):
    return (_trio(center) for center in _centers(samples))


def _select_voiced(centers, states):
    """Pick nearest eligible center on source only; no control signal access."""
    last_stop = 0
    for base in centers:
        selected = None
        candidates = sorted(range(base-SEARCH_FRAMES, base+SEARCH_FRAMES+1),
                            key=lambda c: (abs(c-base), c))
        for center in candidates:
            trio = _trio(center)
            start, stop = trio["before"][0], trio["after"][1]
            if start < last_stop or stop > len(states):
                continue
            eligible = True
            for lo, hi in trio.values():
                window = states[lo:hi]
                n = hi-lo
                if ("octave_ambiguous" in window
                        or sum(s == "voiced" for s in window)*5 < n*4):
                    eligible = False
                    break
            if eligible:
                selected = trio
                last_stop = stop
                break
        yield selected


def _source_voiced_windows(pcm):
    source = resample_poly(pcm.astype(np.float32) / 32768., 1, 3)
    states = [r.status for r in _frame_results(source, len(source)//HOP + 1)]
    return _select_voiced(_centers(len(pcm)), states)


def _perturb(pcm, arm):
    if arm == "identity":
        return pcm
    if arm == "gain":
        return np.rint(pcm * .62).astype(np.int16)
    if arm == "delay":
        return np.pad(pcm, (DELAY_SAMPLES, 0))
    raise ValueError("unknown neutral control")


def _record(report, result):
    report["attempted"] += 1
    if result["status"] == "supported":
        report["supported"] += 1
        if abs(result["excess_dip_semitones"]) >= FALSE_DELTA_SEMITONES:
            report["false_delta_windows"] += 1
    else:
        for status in ("weak_alignment", "weak_joint_voicing", "octave_ambiguous"):
            # A single trial may have multiple abstention reasons.
            if any(w["status"] == status for w in result["windows"].values()):
                report["abstention_reasons"][status] += 1


def audit(paths, policy="fixed"):
    if policy not in POLICIES:
        raise ValueError("unknown window selection policy")
    if not 1 <= len(paths) <= 4:
        raise ValueError("pass one to four distinct clips per audited run")
    resolved = [p.resolve(strict=True) for p in paths]
    if len(set(resolved)) != len(resolved):
        raise ValueError("duplicate audio path")
    arms = {name: dict(attempted=0, supported=0, false_delta_windows=0,
                       abstention_reasons=dict(weak_alignment=0, weak_joint_voicing=0,
                                               octave_ambiguous=0)) for name in ARMS}
    rejected = 0
    with tempfile.TemporaryDirectory(prefix="guarded-pitch-controls-") as tmp:
        a, b = Path(tmp)/"a.wav", Path(tmp)/"b.wav"
        for path in resolved:
            pcm = _load(path)
            wavfile.write(a, NATIVE_SR, pcm)
            proposals = tuple(_windows(len(pcm)) if policy == "fixed" else _source_voiced_windows(pcm))
            windows = [w for w in proposals if w is not None]
            rejected += len(proposals) - len(windows)
            for kind in ARMS:
                control = a if kind == "identity" else b
                if kind != "identity":
                    wavfile.write(b, NATIVE_SR, _perturb(pcm, kind))
                for window in windows:
                    _record(arms[kind], compare_wavs(a, control, window))
    return dict(clips=len(resolved), windows_per_clip=len(PRESPECIFIED_CENTERS),
                window_policy=policy, preselection_rejects=rejected,
                false_delta_threshold_semitones=FALSE_DELTA_SEMITONES, arms=arms,
                human_listening_performed=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wavs", type=Path, nargs="+")
    parser.add_argument("--policy", choices=POLICIES, default="fixed")
    args = parser.parse_args()
    try:
        print(json.dumps(audit(args.wavs, policy=args.policy), sort_keys=True, allow_nan=False))
    except (ValueError, OSError) as exc:
        parser.exit(2, f"Cannot run neutral controls ({type(exc).__name__}).\n")


if __name__ == "__main__":
    main()
