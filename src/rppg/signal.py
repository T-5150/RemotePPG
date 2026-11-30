"""Resampling, pulse extraction (green, CHROM, POS) and bandpass filtering.

All pulse methods take uniformly sampled RGB traces of shape (N, 3) in RGB
order and return a 1-D pulse signal bandpassed to the heart-rate band.

References
- CHROM: de Haan & Jeanne, "Robust pulse rate from chrominance-based rPPG",
  IEEE TBME 2013.
- POS: Wang, den Brinker, Stuijk & de Haan, "Algorithmic principles of remote
  PPG", IEEE TBME 2017.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
from scipy.signal import butter, sosfiltfilt

HR_BAND_HZ = (0.7, 4.0)  # 42 to 240 bpm


# ---------------------------------------------------------------- resampling

def resample_uniform(t: np.ndarray, x: np.ndarray, fs: float,
                     t_start: float | None = None, t_end: float | None = None
                     ) -> tuple[np.ndarray, np.ndarray]:
    """Linearly interpolate irregular samples x(t) onto a uniform grid at `fs` Hz.

    `x` is (N,) or (N, C). Samples with NaN (e.g. no face) are skipped and
    bridged by interpolation. Returns (t_uniform, x_uniform).
    """
    t = np.asarray(t, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    squeeze = x.ndim == 1
    if squeeze:
        x = x[:, None]
    valid = np.isfinite(x).all(axis=1) & np.isfinite(t)
    tv, xv = t[valid], x[valid]
    if len(tv) < 2:
        raise ValueError("need at least 2 valid samples to resample")
    order = np.argsort(tv, kind="stable")
    tv, xv = tv[order], xv[order]
    keep = np.concatenate([[True], np.diff(tv) > 0])  # drop duplicate timestamps
    tv, xv = tv[keep], xv[keep]
    a = tv[0] if t_start is None else t_start
    b = tv[-1] if t_end is None else t_end
    tu = a + np.arange(int(np.floor((b - a) * fs + 1e-9)) + 1) / fs
    xu = np.column_stack([np.interp(tu, tv, xv[:, c]) for c in range(xv.shape[1])])
    return tu, (xu[:, 0] if squeeze else xu)


# ------------------------------------------------------------------ filtering

def bandpass(x: np.ndarray, fs: float, low: float = HR_BAND_HZ[0], high: float = HR_BAND_HZ[1],
             order: int = 4) -> np.ndarray:
    """Zero-phase Butterworth bandpass along axis 0."""
    x = np.asarray(x, dtype=np.float64)
    high = min(high, 0.45 * fs)
    sos = butter(order, [low, high], btype="bandpass", fs=fs, output="sos")
    padlen = min(3 * (2 * len(sos) + 1) * 2, x.shape[0] - 1)
    return sosfiltfilt(sos, x, axis=0, padlen=max(padlen, 0))


def _normalize(rgb: np.ndarray) -> np.ndarray:
    m = rgb.mean(axis=0)
    m[m == 0] = 1.0
    return rgb / m


# ------------------------------------------------------------- pulse methods

def green(rgb: np.ndarray, fs: float) -> np.ndarray:
    """Green channel, normalized by its mean, bandpassed."""
    g = _normalize(np.asarray(rgb, dtype=np.float64))[:, 1] - 1.0
    return bandpass(g, fs)


def chrom(rgb: np.ndarray, fs: float, win_sec: float = 1.6) -> np.ndarray:
    """CHROM (de Haan 2013) with Hann-windowed overlap-add.

    Per window: normalize RGB, project to X = 3R - 2G and Y = 1.5R + G - 1.5B,
    bandpass both, S = Xf - (std Xf / std Yf) * Yf.
    """
    rgb = np.asarray(rgb, dtype=np.float64)
    n = len(rgb)
    L = int(round(win_sec * fs))
    L += L % 2  # even, for 50 % overlap
    if n < L or L < 4:
        L = n - (n % 2)
    # Band-limit the projections over the whole signal (short windows are too
    # short for the IIR filter), then estimate alpha per window.
    norm = _normalize(rgb)
    X = 3 * norm[:, 0] - 2 * norm[:, 1]
    Y = 1.5 * norm[:, 0] + norm[:, 1] - 1.5 * norm[:, 2]
    Xf, Yf = bandpass(X, fs), bandpass(Y, fs)
    out = np.zeros(n)
    hann = np.hanning(L)
    step = L // 2
    for s in range(0, n - L + 1, step):
        xs, ys = Xf[s:s + L], Yf[s:s + L]
        sy = ys.std()
        alpha = xs.std() / sy if sy > 0 else 0.0
        seg = xs - alpha * ys
        out[s:s + L] += hann * (seg - seg.mean())
    return bandpass(out, fs)


def pos(rgb: np.ndarray, fs: float, win_sec: float = 1.6) -> np.ndarray:
    """POS (Wang 2017): project temporally normalized RGB onto the plane
    orthogonal to skin tone, alpha-tune the two projections, overlap-add.
    """
    rgb = np.asarray(rgb, dtype=np.float64)
    n = len(rgb)
    L = max(int(round(win_sec * fs)), 2)
    P = np.array([[0.0, 1.0, -1.0], [-2.0, 1.0, 1.0]])
    H = np.zeros(n)
    for m in range(0, n - L + 1):
        C = rgb[m:m + L]
        mu = C.mean(axis=0)
        if np.any(mu == 0):
            continue
        S = (C / mu) @ P.T  # (L, 2)
        s1 = S[:, 1].std()
        h = S[:, 0] + (S[:, 0].std() / s1 if s1 > 0 else 0.0) * S[:, 1]
        H[m:m + L] += h - h.mean()
    return bandpass(H, fs)


METHODS: dict[str, Callable[[np.ndarray, float], np.ndarray]] = {
    "green": green,
    "chrom": chrom,
    "pos": pos,
}


def extract_pulse(rgb: np.ndarray, fs: float, method: str = "pos") -> np.ndarray:
    """Dispatch to a pulse method by name ('green', 'chrom', 'pos')."""
    try:
        fn = METHODS[method.lower()]
    except KeyError:
        raise ValueError(f"unknown method {method!r}; choose from {sorted(METHODS)}") from None
    return fn(rgb, fs)
