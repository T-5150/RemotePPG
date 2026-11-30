"""The single processing path from raw RGB traces to heart rate.

Both file and webcam modes call `analyze` on (timestamps, RGB) so the
processing is identical regardless of the frame source.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .hr import HrEstimate, sliding_hr, welch_hr
from .signal import extract_pulse, resample_uniform

DEFAULT_FS = 30.0
DEFAULT_WINDOW_S = 15.0


@dataclass
class Analysis:
    method: str
    fs: float
    t: np.ndarray  # uniform time grid (s)
    rgb: np.ndarray  # (N, 3) resampled RGB
    pulse: np.ndarray  # bandpassed pulse
    overall: HrEstimate  # over the whole recording
    hr_t: np.ndarray  # sliding-window centres (s)
    hr_bpm: np.ndarray
    hr_snr_db: np.ndarray


def analyze(t: np.ndarray, rgb: np.ndarray, method: str = "pos", fs: float = DEFAULT_FS,
            window_s: float = DEFAULT_WINDOW_S, step_s: float = 1.0) -> Analysis:
    """Resample irregular (t, RGB) to `fs`, extract the pulse, estimate HR."""
    tu, rgbu = resample_uniform(t, rgb, fs)
    pulse = extract_pulse(rgbu, fs, method)
    overall = welch_hr(pulse, fs)
    hr_t, hr_bpm, hr_snr = sliding_hr(pulse, fs, window_s, step_s, t0=tu[0])
    return Analysis(method, fs, tu, rgbu, pulse, overall, hr_t, hr_bpm, hr_snr)
