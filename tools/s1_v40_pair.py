"""Fail-closed V40 metering for near-sample-aligned same-origin audio."""
from numbers import Integral

import numpy as np
from scipy.signal import butter, sosfiltfilt

from s1_v40_floor import SR, frame_keep, measure

TILE = SR // 10
MAX_KNOWN_OFFSET = SR // 4


def matched_pair(reference, candidate, active, quiet, *, offset_samples=0, sr=SR):
    """Positive offset means a known candidate delay. Never fit a lag to scored audio.

    This is deliberately NOT forced alignment for independently generated speech.
    The caller must verify provenance and native bandwidth independently.
    """
    x, y = (np.asarray(z, dtype=np.float64) for z in (reference, candidate))
    a, q = (np.asarray(z) for z in (active, quiet))
    if (sr != SR or x.ndim != 1 or y.ndim != 1
            or not SR <= len(x) <= 30*SR or len(y) > 31*SR
            or a.shape != x.shape or q.shape != x.shape
            or a.dtype != bool or q.dtype != bool or np.any(a & q)
            or not np.isfinite(x).all() or not np.isfinite(y).all()
            or isinstance(offset_samples, bool) or not isinstance(offset_samples, Integral)
            or abs(offset_samples) > MAX_KNOWN_OFFSET):
        raise ValueError("Invalid fixed-offset paired inputs")
    offset_samples = int(offset_samples)
    start, stop = max(0, -offset_samples), min(len(x), len(y)-offset_samples)
    labeled = a | q
    if stop - start < SR or labeled[:start].any() or labeled[stop:].any():
        raise ValueError("Pair would discard labeled audio")
    x, y, a, q = (x[start:stop], y[start+offset_samples:stop+offset_samples],
                  a[start:stop], q[start:stop])
    base, changed = measure(x, a, q), measure(y, a, q)
    starts = np.arange(0, len(x)-TILE+1, TILE//2)
    starts = starts[frame_keep(a, starts, TILE)]
    if len(starts) < 8 or starts[-1]-starts[0] < SR//2:
        raise ValueError("Insufficient distributed active alignment support")
    band = butter(3, [120, 3500], btype="bandpass", fs=SR, output="sos")
    x_band, y_band = (sosfiltfilt(band, z) for z in (x, y))
    x_tiles, y_tiles = (np.lib.stride_tricks.sliding_window_view(z, TILE)[starts]
                        for z in (x_band, y_band))
    xn, yn = (np.linalg.norm(z, axis=1) for z in (x_tiles, y_tiles))
    strong = xn >= max(1e-6, .15*np.median(xn))
    if strong.sum() < 8 or np.ptp(starts[strong]) < SR//2:
        raise ValueError("Insufficient distributed strong alignment support")
    corr = np.sum(x_tiles[strong]*y_tiles[strong], axis=1) / np.maximum(
        xn[strong]*yn[strong], 1e-20)
    if float(corr.min()) < .70 or float(np.median(corr)) < .92:
        raise ValueError("Alignment failed: don't compare shared quiet masks")
    delta = {k: changed[k]-base[k] for k in base if not k.endswith("_frames")}
    return {"paired_delta": delta, "active_tiles": int(strong.sum()),
            "worst_alignment": float(corr.min()), "median_alignment": float(np.median(corr))}
