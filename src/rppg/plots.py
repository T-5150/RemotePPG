"""Debug plots saved to disk (headless-safe, Agg backend)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .roi import Traces  # noqa: E402

_CH = (("R", "tab:red"), ("G", "tab:green"), ("B", "tab:blue"))


def plot_rgb_traces(traces: Traces, path: str | Path, title: str = "RGB traces") -> Path:
    """One panel per ROI plus the combined trace; also shows frame intervals."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    panels = [("combined", traces.rgb)] + list(traces.rgb_per_roi.items())
    fig, axes = plt.subplots(len(panels) + 1, 1, figsize=(11, 2.2 * (len(panels) + 1)), sharex=True)
    for ax, (name, rgb) in zip(axes, panels):
        for c, (lab, col) in enumerate(_CH):
            ax.plot(traces.t, rgb[:, c], color=col, lw=0.8, label=lab)
        ax.set_ylabel(f"{name}\nmean value")
        ax.legend(loc="upper right", fontsize=7, ncol=3)
        missing = ~traces.face_found
        if missing.any():
            ax.fill_between(traces.t, 0, 1, where=missing, transform=ax.get_xaxis_transform(),
                            color="0.85", step="mid", label="no face")
    ax = axes[-1]
    if len(traces.t) > 1:
        dt = np.diff(traces.t) * 1000
        ax.plot(traces.t[1:], dt, ".", ms=2, color="0.3")
        ax.set_title(f"frame interval: median {np.median(dt):.1f} ms, "
                     f"mean fps {1000 / np.mean(dt):.2f}", fontsize=9)
    ax.ticklabel_format(axis="y", useOffset=False, style="plain")
    ax.set_ylabel("Δt (ms)")
    ax.set_xlabel("time (s)")
    fig.suptitle(f"{title}  (face found in {traces.face_found.mean():.0%} of {len(traces)} frames)")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def plot_pulse(analysis, path: str | Path, truth_bpm: float | None = None) -> Path:
    """Filtered pulse waveform and sliding-window HR (takes a pipeline.Analysis)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    a = analysis
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 5.5), sharex=True)
    ax1.plot(a.t, a.pulse, color="tab:purple", lw=0.8)
    ax1.set_ylabel(f"pulse ({a.method})")
    ax1.set_title(f"filtered pulse, 0.7-4 Hz, resampled to {a.fs:g} Hz")
    ax2.plot(a.hr_t, a.hr_bpm, "o-", ms=3, color="tab:red", label="sliding-window HR")
    ax2.axhline(a.overall.bpm, color="0.4", ls="--", lw=1, label=f"overall {a.overall.bpm:.1f} bpm")
    if truth_bpm is not None:
        ax2.axhline(truth_bpm, color="k", lw=1, label=f"truth {truth_bpm:.1f} bpm")
    ax2.set_ylabel("bpm")
    ax2.set_xlabel("time (s)")
    ax2.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def plot_spectrum(analysis, path: str | Path) -> Path:
    """Welch PSD of the whole pulse signal within the HR band, peak marked."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    e = analysis.overall
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(e.freqs * 60, e.psd, color="tab:blue")
    ax.axvline(e.bpm, color="tab:red", ls="--", label=f"peak {e.bpm:.1f} bpm, SNR {e.snr_db:.1f} dB")
    ax.set_xlabel("frequency (bpm)")
    ax.set_ylabel("power")
    ax.set_title(f"Welch spectrum ({analysis.method})")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path
