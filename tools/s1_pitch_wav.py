"""Read-only matched local pitch comparison for two native generated WAVs."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.fft import dct, rfft, rfftfreq
from scipy.io import wavfile
from scipy.signal.windows import hann
from scipy.signal import resample_poly

from tools.s1_pitch_guard import FRAME, SR, analyze_frame
from tools.s1_pitch_pair import WINDOW_NAMES, summarize_pair

NATIVE_SR = 48000
HOP = 160
MIN_SECONDS = 1
MAX_SECONDS = 15


def read_wav(path):
    sr, pcm = wavfile.read(path, mmap=True)
    if (sr != NATIVE_SR or pcm.dtype != np.int16 or pcm.ndim != 1
            or not MIN_SECONDS * sr <= len(pcm) <= MAX_SECONDS * sr):
        raise ValueError("expected 1-15 seconds of 48 kHz mono 16-bit PCM")
    return resample_poly(pcm.astype(np.float32) / 32768., 1, 3)


def _features(x):
    # Portable MFCC-like features: log triangular Mel band energy, C1-C13.
    # Do not interpret their costs as numerically interchangeable with V48.
    n_fft = 512
    padded = np.pad(x, (n_fft//2, n_fft//2))
    frames = np.lib.stride_tricks.sliding_window_view(padded, n_fft)[::HOP]
    spectrum = np.abs(rfft(frames * hann(n_fft, sym=False), axis=1)) ** 2
    bins = rfftfreq(n_fft, 1/SR)
    bounds = 700 * (10**np.linspace(0., np.log10(1+SR/1400), 42) - 1)
    rise = (bins - bounds[:-2, None]) / (bounds[1:-1, None] - bounds[:-2, None])
    fall = (bounds[2:, None] - bins) / (bounds[2:, None] - bounds[1:-1, None])
    filters = np.maximum(0., np.minimum(rise, fall))
    log_mel = np.log(np.maximum(spectrum @ filters.T, 1.e-12))
    coeff = dct(log_mel, norm="ortho", axis=1)[:, 1:14].T
    return coeff / np.maximum(np.linalg.norm(coeff, axis=0, keepdims=True), 1.e-6)


def _dtw(costs):
    """Forward path within a band about the duration-scaled diagonal."""
    nx, ny = costs.shape
    width = max(2, int(.28 * min(nx, ny)))
    # Discourage dropping/duplicating centers merely to avoid pitch changes.
    warp_penalty = .03
    acc = np.full((nx + 1, ny + 1), np.inf)
    moves = np.full((nx, ny), -1, dtype=np.int8)
    acc[0, 0] = 0.
    for i in range(nx):
        center = round(i * (ny - 1) / max(1, nx - 1))
        for j in range(max(0, center-width), min(ny, center+width+1)):
            a, b, c = acc[i, j], acc[i, j+1] + warp_penalty, acc[i+1, j] + warp_penalty
            if a <= b and a <= c:
                best, move = a, 0
            elif b <= c:
                best, move = b, 1
            else:
                best, move = c, 2
            if np.isfinite(best):
                acc[i+1, j+1] = best + costs[i, j]
                moves[i, j] = move
    i, j = nx-1, ny-1
    path = []
    while i >= 0 and j >= 0:
        move = moves[i, j]
        if move < 0:
            raise ValueError("no valid alignment path")
        path.append((i, j, float(costs[i, j])))
        i -= move != 2
        j -= move != 1
    if path[-1][:2] != (0, 0):
        raise ValueError("alignment did not cover both beginnings")
    return path[::-1]


def _frame_results(x, count):
    return [analyze_frame(x[i*HOP-FRAME//2:i*HOP+FRAME//2])
            if FRAME//2 <= i*HOP <= len(x)-FRAME//2 else analyze_frame([])
            for i in range(count)]


def compare_wavs(candidate_path, control_path, windows):
    """Expect independently verified same-text/reference metadata from caller."""
    candidate, control = read_wav(candidate_path), read_wav(control_path)
    left, right = _features(candidate), _features(control)
    costs = np.clip(1 - left.T @ right, 0, 2)
    path = _dtw(costs)
    return summarize_pair(_frame_results(candidate, left.shape[1]),
                          _frame_results(control, right.shape[1]), path, windows)


def _window_frames(values):
    frames = tuple(round(s * SR / HOP) for s in values)
    if any(abs(i * HOP / SR - s) > 1.e-7 for i, s in zip(frames, values)):
        raise ValueError("window bounds must be on the 10 ms frame grid")
    return frames


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("control", type=Path)
    for name in WINDOW_NAMES:
        parser.add_argument("--" + name, required=True, metavar=("START", "STOP"),
                            nargs=2, type=float, help="candidate seconds, end exclusive")
    args = parser.parse_args()
    try:
        windows = {n: _window_frames(getattr(args, n)) for n in WINDOW_NAMES}
        out = compare_wavs(args.candidate, args.control, windows)
    except (ValueError, OSError, OverflowError) as exc:
        parser.exit(2, f"Cannot compare WAVs ({type(exc).__name__}).\n")
    print(json.dumps(out, allow_nan=False, sort_keys=True))


if __name__ == "__main__":
    main()
