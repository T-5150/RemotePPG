import numpy as np

from rppg.plots import plot_rgb_traces
from rppg.roi import Traces


def test_plot_rgb_traces_writes_png(tmp_path):
    n = 100
    t = np.cumsum(np.random.default_rng(0).uniform(0.03, 0.04, n))
    rgb = np.random.default_rng(1).normal(150, 1, (n, 3))
    found = np.ones(n, bool)
    found[40:45] = False
    rgb[~found] = np.nan
    tr = Traces(t, rgb, {"forehead": rgb.copy(), "left_cheek": rgb.copy()}, found)
    p = plot_rgb_traces(tr, tmp_path / "sub" / "rgb.png")
    assert p.is_file() and p.stat().st_size > 10_000
    assert p.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_plot_pulse_and_spectrum(tmp_path):
    import sys, pathlib
    sys.path.insert(0, str(pathlib.Path(__file__).parent))
    from synth import skin_traces
    from rppg.pipeline import analyze
    from rppg.plots import plot_pulse, plot_spectrum

    t, rgb = skin_traces(duration=20, seed=0)
    a = analyze(t, rgb, "pos")
    for p in (plot_pulse(a, tmp_path / "pulse.png", truth_bpm=72), plot_spectrum(a, tmp_path / "spec.png")):
        assert p.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
