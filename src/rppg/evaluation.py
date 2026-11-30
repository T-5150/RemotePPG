"""Evaluation against ground truth on rPPG datasets (UBFC-rPPG).

Ground-truth HR is computed from the contact-PPG waveform with the *same*
Welch estimator and windows as the camera signal, so both sides are measured
the same way. Supported layouts (auto-detected per subject folder):

- UBFC-rPPG DATASET_2: <subject>/vid.avi + ground_truth.txt
  (3 whitespace-separated rows: PPG waveform, HR from the oximeter, time in s)
- UBFC-rPPG DATASET_1: <subject>/vid.avi + gtdump.xmp
  (CSV rows: time ms, HR, SpO2, PPG waveform)
"""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .hr import sliding_hr, welch_hr
from .pipeline import DEFAULT_FS, DEFAULT_WINDOW_S, analyze
from .signal import bandpass, resample_uniform

VIDEO_NAMES = ("vid.avi", "vid.mp4")


@dataclass
class GroundTruth:
    t: np.ndarray  # s
    ppg: np.ndarray  # contact PPG waveform
    hr_device: np.ndarray | None = None  # oximeter-reported HR (bpm), same length as t


@dataclass
class Subject:
    name: str
    video: Path
    gt_path: Path


def load_ubfc2(path: str | Path) -> GroundTruth:
    rows = [np.array(line.split(), dtype=np.float64) for line in Path(path).read_text().splitlines() if line.strip()]
    if len(rows) < 3:
        raise ValueError(f"{path}: expected 3 rows (PPG, HR, time)")
    ppg, hr, t = rows[0], rows[1], rows[2]
    n = min(len(ppg), len(hr), len(t))
    return GroundTruth(t[:n] - t[0], ppg[:n], hr[:n])


def load_ubfc1(path: str | Path) -> GroundTruth:
    d = np.loadtxt(path, delimiter=",", ndmin=2)
    if d.shape[1] < 4:
        raise ValueError(f"{path}: expected >= 4 columns (time ms, HR, SpO2, PPG)")
    t = d[:, 0] / 1000.0
    return GroundTruth(t - t[0], d[:, 3], d[:, 1])


def load_ground_truth(path: str | Path) -> GroundTruth:
    p = Path(path)
    if p.name == "ground_truth.txt":
        return load_ubfc2(p)
    if p.suffix == ".xmp":
        return load_ubfc1(p)
    raise ValueError(f"unknown ground-truth format: {p}")


def find_subjects(root: str | Path) -> list[Subject]:
    """Every folder under `root` holding a video and a UBFC ground-truth file."""
    subs = []
    for d in sorted({p.parent for p in Path(root).rglob("*") if p.name in VIDEO_NAMES}):
        gt = d / "ground_truth.txt"
        if not gt.is_file():
            gt = d / "gtdump.xmp"
        if gt.is_file():
            subs.append(Subject(d.name, next(d / n for n in VIDEO_NAMES if (d / n).is_file()), gt))
    return subs


def gt_hr(gt: GroundTruth, fs: float = DEFAULT_FS, window_s: float = DEFAULT_WINDOW_S, step_s: float = 1.0):
    """Ground-truth HR from the contact PPG, same estimator as the camera side.
    Returns (overall_bpm, t_center, bpm)."""
    tu, x = resample_uniform(gt.t, gt.ppg, fs)
    x = bandpass(x - x.mean(), fs)
    overall = welch_hr(x, fs).bpm
    tc, bpm, _ = sliding_hr(x, fs, window_s, step_s, t0=tu[0])
    return overall, tc, bpm


@dataclass
class SubjectResult:
    subject: str
    method: str
    est_bpm: float
    gt_bpm: float
    abs_err: float
    snr_db: float
    window_mae: float  # MAE over aligned sliding windows
    n_windows: int
    gt_device_bpm: float  # mean oximeter HR (for reference)
    face_found: float


def evaluate_subject(traces, gt: GroundTruth, method: str, name: str, fs: float = DEFAULT_FS,
                     window_s: float = DEFAULT_WINDOW_S) -> SubjectResult:
    a = analyze(traces.t, traces.rgb, method=method, fs=fs, window_s=window_s)
    g_all, g_t, g_bpm = gt_hr(gt, fs, window_s)
    # align windows by centre time (nearest GT window within half a step)
    errs = []
    for tc, b in zip(a.hr_t, a.hr_bpm):
        j = int(np.argmin(np.abs(g_t - tc)))
        if abs(g_t[j] - tc) <= 0.5:
            errs.append(abs(b - g_bpm[j]))
    dev = float(np.nanmean(gt.hr_device)) if gt.hr_device is not None else float("nan")
    return SubjectResult(name, method, a.overall.bpm, g_all, abs(a.overall.bpm - g_all), a.overall.snr_db,
                         float(np.mean(errs)) if errs else float("nan"), len(errs), dev,
                         float(traces.face_found.mean()))


def summarize(results: list[SubjectResult]) -> dict:
    out = {}
    for m in sorted({r.method for r in results}):
        rs = [r for r in results if r.method == m]
        e = np.array([r.est_bpm for r in rs])
        g = np.array([r.gt_bpm for r in rs])
        err = e - g
        w = np.array([r.window_mae for r in rs])
        out[m] = {
            "n_subjects": len(rs),
            "mae_bpm": float(np.mean(np.abs(err))),
            "rmse_bpm": float(np.sqrt(np.mean(err ** 2))),
            "pearson_r": float(np.corrcoef(e, g)[0, 1]) if len(rs) > 2 and np.std(e) > 0 and np.std(g) > 0 else float("nan"),
            "within_5bpm": float(np.mean(np.abs(err) <= 5)),
            "window_mae_bpm": float(np.nanmean(w)) if np.isfinite(w).any() else float("nan"),
        }
    return out


def write_results(results: list[SubjectResult], summary: dict, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "per_subject.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(asdict(results[0])))
        w.writeheader()
        for r in results:
            w.writerow({k: (round(v, 3) if isinstance(v, float) else v) for k, v in asdict(r).items()})
    (out / "summary.json").write_text(json.dumps(summary, indent=2))


def format_summary(summary: dict) -> str:
    lines = [f"{'method':8s} {'n':>3s} {'MAE':>7s} {'RMSE':>7s} {'r':>6s} {'<=5bpm':>7s} {'winMAE':>7s}"]
    for m, s in summary.items():
        lines.append(f"{m:8s} {s['n_subjects']:3d} {s['mae_bpm']:7.2f} {s['rmse_bpm']:7.2f} "
                     f"{s['pearson_r']:6.3f} {s['within_5bpm']:7.0%} {s['window_mae_bpm']:7.2f}")
    return "\n".join(lines)
