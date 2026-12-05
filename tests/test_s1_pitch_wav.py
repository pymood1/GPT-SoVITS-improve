"""Native WAV / alignment integration controls with synthetic audio only."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from tools.s1_pitch_wav import NATIVE_SR, compare_wavs, read_wav, _dtw, _window_frames

WINDOWS = {"before": (92, 102), "dip": (120, 130), "after": (148, 158)}


def sample(dip=False, delay=0):
    t = np.arange(3 * NATIVE_SR) / NATIVE_SR
    f0 = np.full_like(t, 120.)
    if dip:
        f0[(t >= 1.13) & (t < 1.40)] = 109.
    phase = 2 * np.pi * np.cumsum(f0) / NATIVE_SR
    x = .45 * np.sin(phase)
    for k in range(2, 13):
        # Independent, time-varying timbre to supply alignment landmarks.
        envelope = .04 + .035 * np.cos(2 * np.pi * (.47 + .22*k)*t + k)
        x += envelope * np.sin(k*phase + k)
    x *= np.minimum(1., np.minimum(30*t, 30*(3-t)))
    return np.concatenate((np.zeros(delay), np.round(x * 20000))).astype(np.int16)


class NativePitchWavTests(unittest.TestCase):
    def test_native_wav_alignment_recovers_nonzero_delay_without_dip(self):
        with tempfile.TemporaryDirectory() as d:
            candidate, control = Path(d)/"a.wav", Path(d)/"b.wav"
            wavfile.write(candidate, NATIVE_SR, sample())
            wavfile.write(control, NATIVE_SR, sample(delay=NATIVE_SR//10))
            report = compare_wavs(candidate, control, WINDOWS)
            self.assertEqual(report["status"], "supported")
            self.assertAlmostEqual(report["excess_dip_semitones"], 0., delta=.15)

    def test_native_wav_alignment_retains_true_dip(self):
        with tempfile.TemporaryDirectory() as d:
            candidate, control = Path(d)/"a.wav", Path(d)/"b.wav"
            wavfile.write(candidate, NATIVE_SR, sample(dip=True))
            wavfile.write(control, NATIVE_SR, sample(delay=NATIVE_SR//10))
            report = compare_wavs(candidate, control, WINDOWS)
            self.assertEqual(report["status"], "supported")
            self.assertAlmostEqual(report["excess_dip_semitones"], -1.665, delta=.18)

    def test_reject_wrong_sample_rate_channels_duration_and_float(self):
        x = sample()
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/"bad.wav"
            for rate, audio in ((16000, x), (48000, np.column_stack((x,x))),
                                (48000, x[:3000]), (48000, x.astype(float))):
                wavfile.write(p, rate, audio)
                with self.assertRaises(ValueError):
                    read_wav(p)

    def test_path_preserves_known_stretched_landmarks(self):
        c = np.ones((6, 7), dtype=float)
        expected = [(0, 0), (1, 1), (2, 2), (2, 3), (3, 4), (4, 5), (5, 6)]
        for i, j in expected:
            c[i, j] = 0.
        self.assertEqual([(i, j) for i, j, _ in _dtw(c)], expected)

    def test_window_grid(self):
        self.assertEqual(_window_frames((2.09, 2.14)), (209, 214))
        with self.assertRaises(ValueError):
            _window_frames((2.094, 2.14))


if __name__ == "__main__":
    unittest.main()
