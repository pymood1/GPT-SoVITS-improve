"""Localize apparent pause energy by origin on a single native 48 kHz fragment.

Research only. Never return audio, text, or per-sample traces.
"""
import numpy as np

from tools.s1_v40_floor import HOP, SR, TINY, WINDOW


def _powers(x):
    frames = np.lib.stride_tricks.sliding_window_view(x, WINDOW)[::HOP]
    w = np.hanning(WINDOW)
    freqs = np.fft.rfftfreq(WINDOW, 1/SR)
    p = np.abs(np.fft.rfft(frames*w, axis=1))**2 * (2/(WINDOW*np.sum(w*w)))
    return (np.mean(frames**2, axis=1), p[:, (freqs >= 8000) & (freqs < 16000)].sum(axis=1))


def _summarize(x, anchor):
    power, hf = _powers(x)
    def value(p):
        return 10 * float(np.log10(max(float(np.quantile(p, .9))/anchor, TINY)))
    return {"frames": len(power), "floor_p90_drel": value(power),
            "floor_hf_p90_drel": value(hf), "exact_zero_samples": int(np.count_nonzero(x == 0))}


def inspect_fragment(synthesis, pcm_no_pad, pcm_with_pad, *, pad_samples, sr=SR):
    """Fixed single-fragment no-SR probe on sub-unity, finite float synth output.

    The native no-pad and padded exports must be separate runs of postprocess
    on the same existing tensor, not separate inference calls. Fixed final
    200 ms is a generated edge window, NOT a claim of acoustic silence.
    """
    raw = np.asarray(synthesis)
    a, b = np.asarray(pcm_no_pad), np.asarray(pcm_with_pad)
    n, tail, guard = len(a) if a.ndim else 0, SR//5, SR//10
    if (sr != SR or raw.ndim != 1 or a.ndim != 1 or b.ndim != 1 or raw.size != n
            or raw.dtype.kind != "f" or a.dtype != np.int16 or b.dtype != np.int16
            or not SR <= n <= 30*SR or not isinstance(pad_samples, int)
            or not tail <= pad_samples <= SR or b.size != n + pad_samples
            or not np.isfinite(raw).all() or np.max(np.abs(raw)) > 1):
        raise ValueError("Expected a finite sub-unity native 48 kHz single fragment")
    if not np.array_equal(a, b[:n]):
        raise ValueError("Padding altered generated PCM")
    if np.any(b[n:] != 0):
        raise ValueError("Appended region is not exact-zero native padding")
    mismatch = np.max(np.abs(raw.astype(np.float64)*32767.0 - a.astype(np.float64)))
    if mismatch > .502:
        raise ValueError("PCM differs beyond native float32 rounding tolerance")
    decoded = a.astype(np.float64) / 32767.
    # Fix one anchor across matched waves; do not let padding dilute it.
    core_power, _ = _powers(decoded[guard:n-tail-guard])
    anchor = float(np.quantile(core_power, .75))
    if anchor < 1e-10:
        raise ValueError("No reliable active anchor in generated fragment")
    return {
        "native_prefix_equal": True,
        "generated_samples": n,
        "padding_samples": pad_samples,
        "max_pcm_error_lsb": float(mismatch),
        "generated_edge_before_pcm": _summarize(raw[-tail:].astype(np.float64), anchor),
        "generated_edge_after_pcm": _summarize(decoded[-tail:], anchor),
        "known_padding": _summarize(b[n:n+tail].astype(np.float64) / 32767., anchor),
    }


def probe_native_postprocess(postprocess, fragment, *, sr=SR):
    """Tap an already synthesized tensor and invoke unchanged native export twice."""
    if sr != SR or fragment.ndim != 1:
        raise ValueError("Probe needs one native 48 kHz fragment")
    raw = fragment.detach().float().cpu().numpy().copy()
    actual = []
    for interval in (0.0, 0.3):
        actual_sr, pcm = postprocess([[fragment.detach().clone()]], sr,
                                     split_bucket=False, fragment_interval=interval,
                                     super_sampling=False)
        if actual_sr != sr:
            raise ValueError("Native export changed the sample rate")
        actual.append(pcm)
    return inspect_fragment(raw, *actual, pad_samples=int(sr*.3), sr=sr)
