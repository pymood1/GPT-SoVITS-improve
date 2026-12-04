"""Meter only preannotated interior pauses, not arbitrary low-energy audio."""
from hashlib import sha256
from numbers import Integral

import numpy as np

from tools.s1_v40_floor import HOP, SR, WINDOW, frame_keep, measure

GUARD = int(.060*SR)
MIN_QUIET_FRAMES = 10
LABELS = {"speech", "confirmed_pause", "uncertain", "breath_or_phone", "inserted_padding"}


def pcm_sha(pcm):
    if pcm.ndim != 1 or pcm.dtype != np.int16:
        raise ValueError("Expected mono 16-bit reference PCM")
    return sha256(pcm.astype("<i2", copy=False).tobytes()).hexdigest()


def frozen_masks(reference_pcm, annotations, *, expected_pcm_sha, sr=SR):
    """Labels must be set independently before scoring on the reference PCM.

    Coordinates are half-open sample indices. Unlabeled samples and all
    non-confirmed quiet classes are deliberately excluded.
    """
    pcm = np.asarray(reference_pcm)
    if sr != SR or pcm_sha(pcm) != expected_pcm_sha or not SR <= pcm.size <= 30*SR:
        raise ValueError("Wrong sample rate, duration, or reference PCM digest")
    if len(annotations) > 500:
        raise ValueError("Unexpected annotation count")
    active, quiet = np.zeros((2, pcm.size), dtype=bool)
    offsets = np.arange(0, pcm.size-WINDOW+1, HOP)
    prev = kept = short = 0
    pause_bounds = []
    for start, stop, label in annotations:
        if (isinstance(start, bool) or isinstance(stop, bool) or not isinstance(start, Integral)
                or not isinstance(stop, Integral) or not prev <= start < stop <= pcm.size
                or label not in LABELS):
            raise ValueError("Invalid, overlapping or out-of-order annotation")
        prev = stop
        if label == "speech":
            active[start:stop] = True
        elif label == "confirmed_pause":
            # Recording edges lack the flanking evidence required here.
            if start == 0 or stop == pcm.size:
                raise ValueError("Confirmed pause must be interior, not recording edge")
            a, b = start + GUARD, stop - GUARD
            n = np.count_nonzero((offsets >= a) & (offsets+WINDOW <= b))
            if n < MIN_QUIET_FRAMES:
                short += 1
            else:
                quiet[a:b] = True
                kept += 1
                pause_bounds.append((start, stop))
    if not kept:
        raise ValueError("No confirmed interior pause has enough guarded frames")
    if not all(active[:a].any() and active[b:].any() for a, b in pause_bounds):
        raise ValueError("Confirmed pause requires speech annotations on both sides")
    if frame_keep(active, offsets, WINDOW).sum() < 15:
        raise ValueError("Need independent speech annotation for the level anchor")
    return active, quiet, {"kept_confirmed_intervals": kept, "too_short_intervals": short}


def score_reference(pcm, annotations, *, expected_pcm_sha, sr=SR):
    a, q, coverage = frozen_masks(pcm, annotations, expected_pcm_sha=expected_pcm_sha, sr=sr)
    return {"coverage": coverage, "metrics": measure(np.asarray(pcm)/32768., a, q, sr=sr)}
