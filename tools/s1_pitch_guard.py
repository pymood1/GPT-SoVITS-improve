"""Conservative frame pitch diagnostic; not a naturalness score."""
from dataclasses import dataclass

import numpy as np

SR = 16000
FRAME = 800
MIN_LAG = 36
MAX_LAG = 268


@dataclass(frozen=True)
class FramePitch:
    status: str
    hz: float | None = None
    alternative_hz: float | None = None


def analyze_frame(samples):
    """Report unvoiced, voiced, or octave_ambiguous; never smooth the pitch."""
    x = np.asarray(samples, dtype=float)
    if x.shape != (FRAME,) or not np.isfinite(x).all():
        return FramePitch("invalid")
    x = x - x.mean()
    ac = np.correlate(x, x, "full")[FRAME - 1:]
    if ac[0] <= 1e-10:
        return FramePitch("unvoiced")
    ac /= ac[0]
    peaks = [lag for lag in range(MIN_LAG, MAX_LAG + 1)
             if ac[lag - 1] < ac[lag] >= ac[lag + 1]]
    if not peaks:
        return FramePitch("unvoiced")
    winner = max(peaks, key=lambda lag: ac[lag])
    if ac[winner] < .45:
        return FramePitch("unvoiced")

    def overlap_corr(lag):
        left, right = x[:-lag], x[lag:]
        denom = np.linalg.norm(left) * np.linalg.norm(right)
        return float(np.dot(left, right) / denom) if denom else 0.

    # V48's original correlation falls with overlap length. Check evidence for
    # period doubling with overlap normalization, not a raw peak-height tie.
    # A clean high tone fits both cycles equally and must not be halved.
    doubles = [lag for lag in peaks
               if abs(lag / winner - 2.) <= .10 and ac[lag] >= .45]
    if doubles:
        longer = max(doubles, key=overlap_corr)
        long_corr = overlap_corr(longer)
        if long_corr >= .82 and long_corr - overlap_corr(winner) >= .015:
            return FramePitch("octave_ambiguous", SR / winner, SR / longer)
    return FramePitch("voiced", SR / winner)


def window_median(frames, *, min_frames=5):
    """Use deduplicated frames supplied by caller; abstain on weak support."""
    if min_frames < 5:
        raise ValueError("min_frames must be at least five")
    frames = tuple(frames)
    good = [r.hz for r in frames if r.status == "voiced"]
    # Ambiguous frames are not unvoiced, and dropping many could bias medians.
    ambiguous = sum(r.status == "octave_ambiguous" for r in frames)
    if len(good) < min_frames or len(good) * 5 < len(frames) * 4 or ambiguous:
        return None
    return float(np.median(good))
