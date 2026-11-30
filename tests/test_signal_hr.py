import numpy as np
import pytest
from scipy.signal import welch

from rppg.hr import sliding_hr, welch_hr
from rppg.pipeline import analyze
from rppg.signal import METHODS, bandpass, extract_pulse, resample_uniform
from synth import skin_traces

FS = 30.0


# ---------------------------------------------------------------- resampling

def test_resample_uniform_grid_and_values():
    t = np.array([0.0, 0.03, 0.071, 0.1, 0.145, 0.2])
    x = 2.0 * t + 1.0
    tu, xu = resample_uniform(t, x, fs=50)
    assert np.allclose(np.diff(tu), 1 / 50)
    assert tu[0] == 0.0 and tu[-1] <= 0.2 + 1e-12
    assert np.allclose(xu, 2.0 * tu + 1.0)  # linear signal reproduced exactly


def test_resample_bridges_nan_gaps_multichannel():
    t = np.linspace(0, 1, 11)
    x = np.column_stack([t, 2 * t, 3 * t])
    x[4:6] = np.nan  # no face in two frames
    tu, xu = resample_uniform(t, x, fs=20)
    assert np.isfinite(xu).all()
    assert np.allclose(xu, np.column_stack([tu, 2 * tu, 3 * tu]))


def test_resample_needs_two_valid_samples():
    with pytest.raises(ValueError):
        resample_uniform([0.0, 1.0], [np.nan, 1.0], fs=10)


# ----------------------------------------------------------------- bandpass

def test_bandpass_keeps_band_and_rejects_outside():
    t = np.arange(0, 30, 1 / FS)
    inside = np.sin(2 * np.pi * 1.2 * t)
    low = np.sin(2 * np.pi * 0.1 * t)
    high = np.sin(2 * np.pi * 8.0 * t)
    y = bandpass(inside + low + high, FS)
    mid = slice(150, -150)  # ignore edges
    assert np.corrcoef(y[mid], inside[mid])[0, 1] > 0.99
    f, p = welch(y, FS, nperseg=512)
    p_in = p[np.argmin(abs(f - 1.2))]
    assert p[np.argmin(abs(f - 0.1))] < 1e-3 * p_in
    assert p[np.argmin(abs(f - 8.0))] < 1e-3 * p_in


# --------------------------------------------------------------- HR (Welch)

@pytest.mark.parametrize("bpm", [48, 72, 100, 150, 200])
def test_welch_hr_pure_tone(bpm):
    t = np.arange(0, 15, 1 / FS)
    e = welch_hr(np.sin(2 * np.pi * bpm / 60 * t), FS)
    assert e.bpm == pytest.approx(bpm, abs=0.5)
    assert e.snr_db > 10


def test_sliding_hr_tracks_change_and_validates_window():
    t = np.arange(0, 60, 1 / FS)
    f = np.where(t < 30, 1.0, 1.5)  # 60 -> 90 bpm
    x = np.sin(2 * np.pi * np.cumsum(f) / FS)
    tc, bpm, snr = sliding_hr(x, FS, window_s=10, step_s=1)
    assert len(tc) == len(bpm) == len(snr) == 51
    assert np.all(np.abs(bpm[tc < 24] - 60) < 1.5)
    assert np.all(np.abs(bpm[tc > 36] - 90) < 1.5)
    for bad in (5, 25):
        with pytest.raises(ValueError):
            sliding_hr(x, FS, window_s=bad)


def test_unknown_method_raises():
    with pytest.raises(ValueError):
        extract_pulse(np.ones((100, 3)), FS, "ica")


# ------------------------------------------------- synthetic 72 bpm (spec)

@pytest.mark.parametrize("method", sorted(METHODS))
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_synthetic_72bpm_within_2bpm(method, seed):
    """Fake skin-colour traces with a known 72 bpm pulse plus noise, irregular
    timestamps; the full pipeline must estimate HR within 2 bpm."""
    t, rgb = skin_traces(bpm=72, duration=30, fps=30, seed=seed)
    a = analyze(t, rgb, method=method, fs=FS, window_s=15)
    assert a.overall.bpm == pytest.approx(72, abs=2), f"{method}: {a.overall.bpm:.2f} bpm"
    err = np.abs(a.hr_bpm - 72)
    if method == "green":
        # Green has no illumination-noise cancellation; with HR variability in
        # the signal, individual 15 s windows can stray slightly beyond 2 bpm.
        assert np.median(err) < 2 and err.max() < 3, f"green sliding: {a.hr_bpm.round(1)}"
    else:
        assert np.all(err < 2), f"{method} sliding: {a.hr_bpm.round(1)}"


@pytest.mark.parametrize("method", ["chrom", "pos"])
@pytest.mark.parametrize("bpm", [55, 90, 130])
def test_synthetic_other_rates(method, bpm):
    t, rgb = skin_traces(bpm=bpm, duration=30, fps=30, seed=3)
    a = analyze(t, rgb, method=method)
    assert a.overall.bpm == pytest.approx(bpm, abs=2)


@pytest.mark.parametrize("method", ["chrom", "pos"])
def test_chrom_pos_reject_common_mode_motion(method):
    """A strong periodic intensity change (head bob at 0.9 Hz = 54 bpm) affects
    all channels equally; CHROM/POS should still find the 72 bpm pulse."""
    t, rgb = skin_traces(bpm=72, duration=30, fps=30, seed=4, motion_hz=0.9)
    a = analyze(t, rgb, method=method)
    assert a.overall.bpm == pytest.approx(72, abs=2)


def test_analyze_output_shapes_and_uniform_grid():
    t, rgb = skin_traces(duration=20, fps=25, seed=5)
    a = analyze(t, rgb, method="pos", fs=30)
    assert np.allclose(np.diff(a.t), 1 / 30)
    assert a.rgb.shape == (len(a.t), 3) and a.pulse.shape == a.t.shape
    assert len(a.hr_t) == len(a.hr_bpm) >= 1
