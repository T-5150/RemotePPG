"""GUI tests, run offscreen. Each GUI scenario runs in a subprocess so a Qt or
interpreter crash fails the test instead of killing the whole test run."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "data" / "samples" / "portrait.jpg"
ENV = dict(os.environ, QT_QPA_PLATFORM="offscreen")


def _run(code: str, *args: str, timeout: int = 300) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-c", code, *args], capture_output=True, text=True,
                          timeout=timeout, env=ENV, cwd=ROOT)


def test_pyside_void_calls_do_not_leak_none_refcount():
    """PySide6 6.12.0 decrements None's refcount on void calls such as
    QPainter.drawPath; on Python 3.11 that aborts the interpreter."""
    code = """
import sys
from PySide6.QtCore import QPointF
from PySide6.QtGui import QImage, QPainter, QPainterPath
from PySide6.QtWidgets import QApplication
app = QApplication([])
img = QImage(50, 50, QImage.Format.Format_RGB32)
p = QPainter(img)
path = QPainterPath(QPointF(0, 0)); path.lineTo(QPointF(10, 10))
before = sys.getrefcount(None)
for _ in range(2000):
    p.drawPath(path)
p.end()
print("delta", sys.getrefcount(None) - before)
"""
    r = _run(code)
    assert r.returncode == 0, r.stderr[-500:]
    assert abs(int(r.stdout.split("delta")[1])) < 50


def test_snr_quality_labels():
    from rppg.gui import snr_quality
    assert snr_quality(None)[0] == "—"
    assert snr_quality(8.0)[0] == "good signal"
    assert snr_quality(2.0)[0] == "fair signal"
    assert snr_quality(-3.0)[0] == "weak signal"


def _make_pulse_video(path: Path, seconds=12.0, fps=30.0, bpm=72.0):
    import cv2
    import numpy as np
    img = cv2.imread(str(SAMPLE))
    img = cv2.resize(img, (410, 512)).astype(np.float32)
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"FFV1"), fps, (410, 512))
    gain = np.array([0.53, 0.77, 0.33]) / 0.543  # BGR blood-like
    for i in range(int(seconds * fps)):
        p = np.sin(2 * np.pi * bpm / 60 * i / fps)
        noise = np.random.default_rng(i).normal(0, 1.0, img.shape)
        vw.write(np.clip(img * (1 - 0.006 * p * gain) + noise, 0, 255).astype(np.uint8))
    vw.release()


@pytest.mark.skipif(not SAMPLE.is_file(), reason="sample face image not downloaded")
def test_gui_end_to_end_with_file_and_overlay(tmp_path):
    video = tmp_path / "pulse.avi"
    _make_pulse_video(video)
    code = """
import os, sys, time
from PySide6.QtWidgets import QMessageBox
def _fail(parent, title, text, *a, **k):  # an error dialog would block an offscreen run forever
    print("ERROR DIALOG:", title, text, file=sys.stderr, flush=True)
    os._exit(3)
QMessageBox.critical = staticmethod(_fail)
from rppg.gui import QApplication, MainWindow
app = QApplication([])
win = MainWindow(); win.resize(1200, 760); win.show()
assert win.btn_start.text() == "Start"
win.set_file(sys.argv[1])
assert win.rb_file.isChecked() and win.lbl_file.text().endswith("pulse.avi")
win.chk_realtime.setChecked(False)
win.chk_overlay.setChecked(True)
assert win.sl_amp.isEnabled() and win.settings.overlay
win.sl_amp.setValue(150); assert win.settings.amplification == 150
win.cb_method.setCurrentIndex(win.cb_method.findData("chrom")); assert win.settings.method == "chrom"
assert win.start() and win.btn_start.text() == "Stop"
t0 = time.time()
while win.engine.isRunning() and time.time() - t0 < 200:
    app.processEvents(); time.sleep(0.005)
for _ in range(20):
    app.processEvents(); time.sleep(0.01)
st = win.last_state
assert win.engine.frames == 360, win.engine.frames
assert win.video.pixmap() is not None and not win.video.pixmap().isNull()
assert st.bpm is not None and abs(st.bpm - 72) < 3, st.bpm
assert win.lbl_bpm.text() != "--"
assert win.wave.wave is not None
assert win.btn_start.text() == "Start"   # reset after the file ended
win.grab().save(sys.argv[2])
print("OK", st.bpm)
"""
    shot = tmp_path / "gui.png"
    r = _run(code, str(video), str(shot))
    assert r.returncode == 0, r.stderr[-1500:]
    assert "OK" in r.stdout and shot.is_file()


def test_gui_start_without_source_is_refused():
    code = """
from PySide6.QtWidgets import QMessageBox
QMessageBox.information = staticmethod(lambda *a, **k: None)
from rppg.gui import QApplication, MainWindow
app = QApplication([])
win = MainWindow()
win.rb_file.setChecked(True)
assert win.start() is False and win.engine is None
print("OK")
"""
    r = _run(code)
    assert r.returncode == 0 and "OK" in r.stdout, r.stderr[-800:]


def test_list_cameras_probes_indices_off_linux(monkeypatch):
    import cv2
    from rppg import gui

    class Cap:
        def __init__(self, i, backend):
            self.i = i

        def isOpened(self):
            return self.i in (0, 2)

        def release(self):
            pass

    monkeypatch.setattr(gui.sys, "platform", "win32")
    monkeypatch.setattr(cv2, "VideoCapture", Cap)
    assert gui.list_cameras() == [("0", "Camera 0"), ("2", "Camera 2")]
