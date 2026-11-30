"""CLI and evaluation tests on a tiny synthetic dataset in UBFC-rPPG layout.

These check the machinery (parsing, alignment, metrics, outputs). They are
NOT accuracy results: the 'videos' are a still photo with an injected pulse.
"""

import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from rppg.cli import main as cli_main
from rppg.evaluation import find_subjects, gt_hr, load_ubfc1, load_ubfc2, summarize, SubjectResult

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "data" / "samples" / "portrait.jpg"
PBV = np.array([0.33, 0.77, 0.53])  # RGB


def _ppg(t, bpm):
    ph = 2 * np.pi * bpm / 60 * t
    return np.sin(ph) + 0.3 * np.sin(2 * ph + 0.8)


def _make_video(path, bpm, seconds=12.0, fps=30.0):
    img = cv2.imread(str(SAMPLE))
    img = cv2.resize(img, (img.shape[1] // 2, img.shape[0] // 2)).astype(np.float64)
    h, w = img.shape[:2]
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"FFV1"), fps, (w, h))
    if not vw.isOpened():
        pytest.skip("FFV1 codec unavailable")
    gain_bgr = (PBV / PBV.mean())[::-1]
    for i in range(int(seconds * fps)):
        p = _ppg(i / fps, bpm) / 1.3
        vw.write(np.clip(img * (1 + 0.006 * p * gain_bgr), 0, 255).astype(np.uint8))
    vw.release()


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    if not SAMPLE.is_file():
        pytest.skip("sample face image not downloaded (run tests/test_roi.py first)")
    root = tmp_path_factory.mktemp("UBFC") / "DATASET_2"
    for name, bpm in (("subject1", 72.0), ("subject2", 96.0)):
        d = root / name
        d.mkdir(parents=True)
        _make_video(d / "vid.avi", bpm)
        t = np.arange(0, 12, 1 / 60)  # oximeter at 60 Hz, different rate from video
        rows = [_ppg(t, bpm), np.full_like(t, bpm), t + 1000.0]  # absolute time offset
        (d / "ground_truth.txt").write_text("\n".join(" ".join(f"{v:.6e}" for v in r) for r in rows) + "\n")
    (root / "notes").mkdir()  # non-subject folder is ignored
    return root


# ------------------------------------------------------------ parsers

def test_load_ubfc2(tmp_path):
    p = tmp_path / "ground_truth.txt"
    p.write_text("1 2 3\n70 71 72\n10.0 10.5 11.0\n")
    g = load_ubfc2(p)
    assert g.t.tolist() == [0.0, 0.5, 1.0] and g.ppg.tolist() == [1, 2, 3] and g.hr_device.tolist() == [70, 71, 72]


def test_load_ubfc1(tmp_path):
    p = tmp_path / "gtdump.xmp"
    p.write_text("1000,70,98,5\n1040,71,98,6\n1080,72,97,7\n")
    g = load_ubfc1(p)
    assert np.allclose(g.t, [0, 0.04, 0.08]) and g.ppg.tolist() == [5, 6, 7] and g.hr_device.tolist() == [70, 71, 72]


def test_gt_hr_from_ppg(tmp_path):
    from rppg.evaluation import GroundTruth
    t = np.arange(0, 30, 1 / 64)
    overall, tc, bpm = gt_hr(GroundTruth(t, _ppg(t, 66.0)))
    assert overall == pytest.approx(66, abs=0.5) and np.all(np.abs(bpm - 66) < 1)


def test_summarize_metrics():
    rs = [SubjectResult(f"s{i}", "pos", e, g, abs(e - g), 10, abs(e - g), 5, g, 1.0)
          for i, (e, g) in enumerate([(70, 72), (80, 80), (95, 90)])]
    s = summarize(rs)["pos"]
    assert s["mae_bpm"] == pytest.approx(7 / 3)
    assert s["rmse_bpm"] == pytest.approx(np.sqrt((4 + 0 + 25) / 3))
    assert s["within_5bpm"] == pytest.approx(1.0)


# ------------------------------------------------- end-to-end (synthetic)

def test_find_subjects(dataset):
    subs = find_subjects(dataset.parent)
    assert [s.name for s in subs] == ["subject1", "subject2"]


def test_cli_file_with_plots(dataset, tmp_path, capsys):
    out = tmp_path / "o"
    rc = cli_main(["file", str(dataset / "subject1" / "vid.avi"), "--method", "pos", "--plots",
                   "--save-traces", "--out", str(out), "-q"])
    assert rc == 0
    txt = capsys.readouterr().out
    assert "overall HR" in txt
    bpm = float(txt.split("overall HR:")[1].split("bpm")[0])
    assert bpm == pytest.approx(72, abs=2)
    for f in ("rgb_traces.png", "pulse.png", "spectrum.png", "roi_overlay.png", "traces.npz", "hr.csv"):
        assert (out / f).is_file(), f


def test_cli_rejects_bad_window(dataset):
    with pytest.raises(SystemExit):
        cli_main(["file", str(dataset / "subject1" / "vid.avi"), "--window", "30"])


def test_python_dash_m_entrypoint():
    r = subprocess.run([sys.executable, "-m", "rppg", "--help"], capture_output=True, text=True)
    assert r.returncode == 0 and "file" in r.stdout


def test_eval_script_end_to_end(dataset, tmp_path):
    out = tmp_path / "eval"
    r = subprocess.run([sys.executable, str(ROOT / "eval.py"), str(dataset), "--out", str(out),
                        "--methods", "chrom", "pos", "--window", "10"],
                       capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr
    summary = json.loads((out / "summary.json").read_text())
    assert set(summary) == {"chrom", "pos"}
    for m, s in summary.items():
        assert s["n_subjects"] == 2
        assert s["mae_bpm"] < 2, (m, s)
    assert (out / "per_subject.csv").read_text().count("\n") == 5  # header + 2 subjects x 2 methods
    assert len(list((out / "cache").glob("*.npz"))) == 2
    # second run uses the cache
    r2 = subprocess.run([sys.executable, str(ROOT / "eval.py"), str(dataset), "--out", str(out),
                         "--methods", "pos", "--window", "10"], capture_output=True, text=True, cwd=ROOT)
    assert r2.returncode == 0 and "extracting" not in r2.stderr
