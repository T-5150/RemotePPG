import glob
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from rppg.sources import Frame, FrameSource, VideoFileSource, WebcamSource


def _write_video(path, n=60, fps=30.0, size=(64, 48)):
    w, h = size
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (w, h))
    assert vw.isOpened()
    for i in range(n):
        img = np.full((h, w, 3), i * 4 % 256, np.uint8)
        vw.write(img)
    vw.release()


@pytest.fixture
def video(tmp_path):
    p = tmp_path / "clip.avi"
    _write_video(p, n=60, fps=30.0)
    return p


def test_videofile_yields_frames_and_timestamps(video):
    with VideoFileSource(video) as src:
        assert isinstance(src, FrameSource)
        assert src.nominal_fps == pytest.approx(30.0)
        frames = list(src)
    assert len(frames) == 60
    img, t = frames[0]  # unpacks as (frame, timestamp)
    assert img.shape == (48, 64, 3) and img.dtype == np.uint8
    ts = np.array([f.timestamp for f in frames])
    assert ts[0] == pytest.approx(0.0)
    assert np.all(np.diff(ts) > 0)
    assert np.diff(ts) == pytest.approx(np.full(59, 1 / 30), abs=1e-3)
    assert ts[-1] == pytest.approx(59 / 30, abs=1e-3)


def test_videofile_missing_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        VideoFileSource(tmp_path / "nope.mp4")


class FakeCapture:
    """Mimics cv2.VideoCapture for webcam tests without hardware."""

    def __init__(self, n=5, opened=True):
        self.n, self.i, self.opened, self.released = n, 0, opened, False
        self.props = {}

    def isOpened(self):
        return self.opened

    def set(self, prop, val):
        self.props[prop] = val
        return True

    def get(self, prop):
        return self.props.get(prop, 0.0)

    def read(self):
        if self.i >= self.n:
            return False, None
        self.i += 1
        return True, np.zeros((4, 4, 3), np.uint8)

    def release(self):
        self.released = True


def test_webcam_uses_real_irregular_timestamps():
    cap = FakeCapture(n=5)
    times = iter([100.0, 100.030, 100.071, 100.100, 100.145, 100.2])
    src = WebcamSource(capture_factory=lambda: cap, clock=lambda: next(times))
    with src:
        ts = [t for _, t in src]
    assert ts == pytest.approx([0.0, 0.030, 0.071, 0.100, 0.145])
    assert cap.released
    assert src.nominal_fps == pytest.approx(30.0)


def test_webcam_max_frames():
    src = WebcamSource(capture_factory=lambda: FakeCapture(n=100), max_frames=3)
    assert len(list(src)) == 3


def test_webcam_unopened_raises():
    with pytest.raises(RuntimeError):
        WebcamSource(capture_factory=lambda: FakeCapture(opened=False))


@pytest.mark.skipif(not glob.glob("/dev/video*"), reason="no camera device")
def test_real_webcam_smoke():
    try:
        src = WebcamSource(0, max_frames=10)
    except RuntimeError as e:
        pytest.skip(str(e))
    with src:
        frames = list(src)
    assert frames, "camera opened but returned no frames"
    assert isinstance(frames[0], Frame)
    ts = [f.timestamp for f in frames]
    assert all(b > a for a, b in zip(ts, ts[1:]))


UBFC_SAMPLE = Path(__file__).resolve().parents[1] / "data" / "UBFC-rPPG" / "DATASET_2" / "subject1" / "vid.avi"


@pytest.mark.skipif(not UBFC_SAMPLE.is_file(), reason="UBFC-rPPG not downloaded")
def test_reads_ubfc_raw_avi_without_crashing():
    """opencv-contrib-python 4.13+ segfaults decoding UBFC's uncompressed AVI.
    Run in a subprocess so a crash shows up as a test failure, not a dead run."""
    code = ("import sys; from rppg.sources import VideoFileSource\n"
            "src = VideoFileSource(sys.argv[1]); fr = [f for _, f in zip(range(30), src)]\n"
            "assert len(fr) == 30 and fr[0].image.shape == (480, 640, 3)\n"
            "print('ok', fr[-1].timestamp)")
    r = subprocess.run([sys.executable, "-c", code, str(UBFC_SAMPLE)], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, f"exit {r.returncode}: {r.stderr[-500:]}"


@pytest.mark.parametrize("platform, attr", [("linux", "CAP_V4L2"), ("win32", "CAP_DSHOW"),
                                             ("darwin", "CAP_AVFOUNDATION"), ("freebsd14", "CAP_ANY")])
def test_camera_backend_per_platform(monkeypatch, platform, attr):
    from rppg import sources
    monkeypatch.setattr(sources.sys, "platform", platform)
    assert sources.camera_backend() == getattr(cv2, attr)
