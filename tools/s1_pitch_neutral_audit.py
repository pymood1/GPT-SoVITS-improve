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

from tools.s1_pitch_wav import NATIVE_SR, compare_wavs

PRESPECIFIED_CENTERS = (.3, .5, .7)
FALSE_DELTA_SEMITONES = .5
DELAY_SAMPLES = NATIVE_SR // 10
ARMS = ("identity", "gain", "delay")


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


def _windows(samples):
    for frac in PRESPECIFIED_CENTERS:
        center = round(samples * frac / (NATIVE_SR / 100))
        yield dict(before=(center-13, center-5), dip=(center-4, center+4),
                   after=(center+5, center+13))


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


def audit(paths):
    if not 1 <= len(paths) <= 4:
        raise ValueError("pass one to four distinct clips per audited run")
    resolved = [p.resolve(strict=True) for p in paths]
    if len(set(resolved)) != len(resolved):
        raise ValueError("duplicate audio path")
    arms = {name: dict(attempted=0, supported=0, false_delta_windows=0,
                       abstention_reasons=dict(weak_alignment=0, weak_joint_voicing=0,
                                               octave_ambiguous=0)) for name in ARMS}
    with tempfile.TemporaryDirectory(prefix="guarded-pitch-controls-") as tmp:
        a, b = Path(tmp)/"a.wav", Path(tmp)/"b.wav"
        for path in resolved:
            pcm = _load(path)
            wavfile.write(a, NATIVE_SR, pcm)
            windows = tuple(_windows(len(pcm)))
            for kind in ARMS:
                control = a if kind == "identity" else b
                if kind != "identity":
                    wavfile.write(b, NATIVE_SR, _perturb(pcm, kind))
                for window in windows:
                    _record(arms[kind], compare_wavs(a, control, window))
    return dict(clips=len(resolved), windows_per_clip=len(PRESPECIFIED_CENTERS),
                false_delta_threshold_semitones=FALSE_DELTA_SEMITONES, arms=arms,
                human_listening_performed=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wavs", type=Path, nargs="+")
    args = parser.parse_args()
    try:
        print(json.dumps(audit(args.wavs), sort_keys=True, allow_nan=False))
    except (ValueError, OSError) as exc:
        parser.exit(2, f"Cannot run neutral controls ({type(exc).__name__}).\n")


if __name__ == "__main__":
    main()
