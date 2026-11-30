"""Smoke test for a packaged build: run the bundled executable on a synthetic
face video with a known 72 bpm pulse and check the reported heart rate.

    uv run python packaging/smoke_test.py <path to rppg / rppg-cli.exe / .AppImage>
"""

import re
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "data" / "samples" / "portrait.jpg"
SAMPLE_URL = "https://storage.googleapis.com/mediapipe-assets/portrait.jpg"


def make_video(path: Path, bpm=72.0, seconds=15.0, fps=30.0) -> None:
    if not SAMPLE.is_file():
        SAMPLE.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(SAMPLE_URL, SAMPLE)
    img = cv2.resize(cv2.imread(str(SAMPLE)), (410, 512)).astype(np.float32)
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"FFV1"), fps, (410, 512))
    assert vw.isOpened(), "cannot write FFV1 video"
    gain = np.array([0.53, 0.77, 0.33]) / 0.543  # BGR, blood-like
    for i in range(int(seconds * fps)):
        p = np.sin(2 * np.pi * bpm / 60 * i / fps)
        noise = np.random.default_rng(i).normal(0, 1.0, img.shape)
        vw.write(np.clip(img * (1 - 0.006 * p * gain) + noise, 0, 255).astype(np.uint8))
    vw.release()


def main() -> int:
    exe = Path(sys.argv[1]).resolve()
    r = subprocess.run([str(exe), "--help"], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0 and "gui" in r.stdout, f"--help failed: {r.returncode}\n{r.stdout}\n{r.stderr}"
    with tempfile.TemporaryDirectory() as d:
        video = Path(d) / "pulse.avi"
        make_video(video)
        r = subprocess.run([str(exe), "file", str(video), "-q"], capture_output=True, text=True, timeout=600)
    print(r.stdout)
    assert r.returncode == 0, f"exit {r.returncode}\n{r.stderr[-2000:]}"
    m = re.search(r"overall HR: ([\d.]+) bpm", r.stdout)
    assert m, "no heart rate in output"
    bpm = float(m.group(1))
    assert abs(bpm - 72) < 3, f"expected ~72 bpm, got {bpm}"
    print(f"smoke test OK: {bpm:.1f} bpm (expected 72)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
