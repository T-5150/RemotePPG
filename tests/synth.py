"""Synthetic skin-colour traces with a known pulse, for testing."""

import numpy as np

# Relative pulsatile strength per channel for skin (de Haan & Jeanne 2013).
PBV = np.array([0.33, 0.77, 0.53])
SKIN_RGB = np.array([180.0, 130.0, 105.0])


def skin_traces(bpm=72.0, duration=30.0, fps=30.0, seed=0, pulse_amp=0.003,
                lum_noise=0.004, sensor_noise=0.15, jitter=0.25, motion_hz=None,
                drift=0.02, harmonic=0.3):
    """Return (t, rgb) with irregular timestamps.

    - pulse: relative amplitude `pulse_amp` of the DC level, distributed over
      channels as PBV, with a 2nd harmonic for a realistic waveform.
    - lum_noise: random-walk-ish intensity changes common to all channels
      (illumination / motion), which CHROM and POS are designed to cancel.
    - motion_hz: optionally a strong periodic intensity change at this
      frequency (e.g. head bobbing).
    - sensor_noise: white noise on each channel, in pixel-value units.
    - jitter: frame-interval jitter as a fraction of 1/fps.
    - drift: slow linear relative drift of the illumination over the recording.
    """
    rng = np.random.default_rng(seed)
    n = int(duration * fps)
    dt = (1.0 / fps) * (1.0 + jitter * rng.uniform(-1, 1, n))
    t = np.concatenate([[0.0], np.cumsum(dt[1:])])
    f = bpm / 60.0
    phase = 2 * np.pi * f * t + 0.3 * np.sin(2 * np.pi * 0.25 * t)  # mild HR variability
    wave = np.sin(phase) + harmonic * np.sin(2 * phase + 0.8)
    wave /= np.abs(wave).max()

    # common-mode intensity: smoothed noise + drift (+ optional periodic motion)
    lum = np.convolve(rng.normal(0, 1, n), np.ones(15) / 15, mode="same")
    lum = lum_noise * lum / (lum.std() + 1e-12)
    lum += drift * t / t[-1]
    if motion_hz is not None:
        lum += 0.01 * np.sin(2 * np.pi * motion_hz * t)

    rel = 1.0 + lum[:, None] + pulse_amp * wave[:, None] * (PBV / PBV.mean())[None, :]
    rgb = SKIN_RGB[None, :] * rel + rng.normal(0, sensor_noise, (n, 3))
    return t, rgb
