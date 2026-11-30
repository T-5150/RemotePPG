"""Heart-rate estimation: Welch spectral peak inside the HR band, over a
sliding 10 to 20 s window.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import welch

from .signal import HR_BAND_HZ

MIN_WINDOW_S = 10.0
MAX_WINDOW_S = 20.0


@dataclass
class HrEstimate:
    bpm: float
    snr_db: float  # power near f0 and its 1st harmonic vs. the rest of the band
    freqs: np.ndarray  # Hz
    psd: np.ndarray


def welch_hr(pulse: np.ndarray, fs: float, band: tuple[float, float] = HR_BAND_HZ,
             seg_sec: float = 8.0, nfft_min: int = 8192) -> HrEstimate:
    """Peak of the Welch PSD within `band`, refined by parabolic interpolation.

    Segments of `seg_sec` (capped at the signal length) with 50 % overlap;
    zero-padding to `nfft_min` points gives a fine frequency grid.
    """
    x = np.asarray(pulse, dtype=np.float64)
    x = x - x.mean()
    nper = min(len(x), int(round(seg_sec * fs)))
    if nper < 8:
        raise ValueError("signal too short for spectral estimation")
    nfft = max(nfft_min, 1 << int(np.ceil(np.log2(nper))))
    f, p = welch(x, fs=fs, nperseg=nper, noverlap=nper // 2, nfft=nfft, window="hann", detrend="constant")
    inband = (f >= band[0]) & (f <= band[1])
    idx = np.flatnonzero(inband)
    k = idx[np.argmax(p[idx])]
    f0 = f[k]
    if 0 < k < len(p) - 1:  # parabolic interpolation on log power
        a, b, c = np.log(p[k - 1:k + 2] + 1e-30)
        denom = a - 2 * b + c
        if denom != 0:
            f0 = f[k] + 0.5 * (a - c) / denom * (f[1] - f[0])
    # signal band must cover the Hann main lobe (±2 bins of 1/T)
    snr = _snr_db(f, p, f0, band, half_width=max(0.1, 2.0 * fs / nper))
    return HrEstimate(float(f0 * 60.0), snr, f[inband], p[inband])


def _snr_db(f: np.ndarray, p: np.ndarray, f0: float, band, half_width: float = 0.1) -> float:
    """de Haan-style SNR: power within ±half_width of f0 and 2*f0 vs. rest of band."""
    inband = (f >= band[0]) & (f <= band[1] * 2)
    sig = inband & ((np.abs(f - f0) <= half_width) | (np.abs(f - 2 * f0) <= half_width))
    noise = inband & ~sig
    ps, pn = p[sig].sum(), p[noise].sum()
    if ps <= 0 or pn <= 0:
        return float("nan")
    return float(10 * np.log10(ps / pn))


def sliding_hr(pulse: np.ndarray, fs: float, window_s: float = 15.0, step_s: float = 1.0,
               t0: float = 0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """HR over a sliding window. Returns (t_center, bpm, snr_db).

    `window_s` must be within 10 to 20 s. If the signal is shorter than the
    window, a single estimate over the whole signal is returned.
    """
    if not MIN_WINDOW_S <= window_s <= MAX_WINDOW_S:
        raise ValueError(f"window_s must be in [{MIN_WINDOW_S}, {MAX_WINDOW_S}] s, got {window_s}")
    x = np.asarray(pulse, dtype=np.float64)
    W = int(round(window_s * fs))
    S = max(1, int(round(step_s * fs)))
    if len(x) <= W:
        e = welch_hr(x, fs)
        return np.array([t0 + len(x) / (2 * fs)]), np.array([e.bpm]), np.array([e.snr_db])
    tc, bpm, snr = [], [], []
    for s in range(0, len(x) - W + 1, S):
        e = welch_hr(x[s:s + W], fs)
        tc.append(t0 + (s + W / 2) / fs)
        bpm.append(e.bpm)
        snr.append(e.snr_db)
    return np.array(tc), np.array(bpm), np.array(snr)
