"""Desktop app (PySide6): choose a camera or video file, see the video with skin
ROIs and an optional amplified pulse overlay, a live waveform and the heart rate.

Processing runs on a worker thread and uses the same LiveProcessor / pipeline
as `python -m rppg live`, so results are identical to the CLI.
"""

from __future__ import annotations

import copy
import os
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

# OpenCV's wheel points Qt at its own bundled Qt5 plugins; PySide6 must use its own.
for _k in ("QT_QPA_PLATFORM_PLUGIN_PATH", "QT_QPA_FONTDIR"):
    os.environ.pop(_k, None)

from PySide6.QtCore import QPointF, QRectF, Qt, QThread, Signal  # noqa: E402
from PySide6.QtGui import QColor, QFont, QImage, QLinearGradient, QPainter, QPainterPath, QPen, QPixmap  # noqa: E402
from PySide6.QtWidgets import (  # noqa: E402
    QApplication,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QRadioButton,
    QSizePolicy,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from .hr import MAX_WINDOW_S, MIN_WINDOW_S  # noqa: E402
from .magnify import PulseMagnifier  # noqa: E402
from .pipeline import DEFAULT_WINDOW_S  # noqa: E402
from .roi import FaceRoiExtractor, draw_rois  # noqa: E402
from .signal import METHODS  # noqa: E402
from .sources import VideoFileSource, WebcamSource  # noqa: E402
from .viewer import LiveProcessor  # noqa: E402

ACCENT = "#ff4d6d"
BG = "#0f1117"
CARD = "#171a23"
TEXT = "#e6e8ee"
MUTED = "#8a90a2"

STYLE = f"""
* {{ font-family: "Inter", "Noto Sans", "DejaVu Sans", sans-serif; color: {TEXT}; }}
QMainWindow, QWidget#root {{ background: {BG}; }}
QFrame#sidebar {{ background: {CARD}; border-right: 1px solid #232736; }}
QFrame#card {{ background: {CARD}; border: 1px solid #232736; border-radius: 14px; }}
QLabel#section {{ color: {MUTED}; font-size: 11px; font-weight: 600; letter-spacing: 1.5px; margin-top: 14px; }}
QLabel#title {{ font-size: 18px; font-weight: 700; }}
QLabel#subtitle {{ color: {MUTED}; font-size: 11px; }}
QLabel#bpm {{ font-size: 64px; font-weight: 300; }}
QLabel#unit {{ color: {MUTED}; font-size: 14px; }}
QLabel#meta {{ color: {MUTED}; font-size: 12px; }}
QLabel#footer {{ color: #5c6275; font-size: 10px; }}
QComboBox, QSpinBox, QLineEdit {{
    background: #0f1117; border: 1px solid #2a2f40; border-radius: 8px; padding: 6px 8px; }}
QComboBox QAbstractItemView {{ background: {CARD}; selection-background-color: #2a2f40; }}
QPushButton {{ background: #232736; border: none; border-radius: 8px; padding: 8px 12px; }}
QPushButton:hover {{ background: #2c3142; }}
QPushButton#primary {{ background: {ACCENT}; color: white; font-weight: 600; padding: 11px; font-size: 14px; }}
QPushButton#primary:hover {{ background: #ff6b85; }}
QPushButton#primary[running="true"] {{ background: #2c3142; color: {TEXT}; }}
QRadioButton, QCheckBox {{ spacing: 8px; padding: 3px 0; }}
QRadioButton::indicator, QCheckBox::indicator {{ width: 16px; height: 16px; }}
QSlider::groove:horizontal {{ height: 4px; background: #2a2f40; border-radius: 2px; }}
QSlider::sub-page:horizontal {{ background: {ACCENT}; border-radius: 2px; }}
QSlider::handle:horizontal {{ background: white; width: 14px; margin: -6px 0; border-radius: 7px; }}
"""


def list_cameras(max_index: int = 5) -> list[tuple[str, str]]:
    """[(device, human name)]. Linux: /sys/class/video4linux. Elsewhere: probe indices."""
    if not sys.platform.startswith("linux"):
        from .sources import camera_backend
        found = []
        for i in range(max_index + 1):
            cap = cv2.VideoCapture(i, camera_backend())
            ok = cap.isOpened()
            cap.release()
            if ok:
                found.append((str(i), f"Camera {i}"))
        return found
    out = []
    base = Path("/sys/class/video4linux")
    for d in sorted(base.glob("video*"), key=lambda p: int(p.name[5:]) if p.name[5:].isdigit() else 0):
        name = (d / "name").read_text().strip() if (d / "name").is_file() else d.name
        out.append((f"/dev/{d.name}", name))
    return out


def snr_quality(snr_db: float | None) -> tuple[str, str]:
    """Heuristic label for the spectral SNR (not calibrated against accuracy)."""
    if snr_db is None or not np.isfinite(snr_db):
        return "—", MUTED
    if snr_db >= 5:
        return "good signal", "#3ddc97"
    if snr_db >= 0:
        return "fair signal", "#ffc857"
    return "weak signal", "#ff6b6b"


@dataclass
class Settings:
    method: str = "pos"
    window_s: float = DEFAULT_WINDOW_S
    overlay: bool = False
    amplification: float = 100.0
    show_rois: bool = True
    realtime: bool = True


class Engine(QThread):
    """Worker thread: frame source -> ROI -> LiveProcessor (+ magnifier)."""

    # The newest frame and state are kept behind a lock and the signal only says
    # "something new". If the UI falls behind, stale frames are dropped instead
    # of piling up in the event queue.
    frame_ready = Signal()
    status = Signal(str)
    failed = Signal(str)

    def __init__(self, source_spec: tuple[str, str], settings: Settings):
        super().__init__()
        self.source_spec = source_spec  # ("camera", "/dev/video0") or ("file", path)
        self.settings = settings
        self._stop = False
        self.frames = 0
        self._lock = threading.Lock()
        self._latest: tuple[QImage, object] | None = None

    def take_latest(self):
        """(QImage, LiveState) of the newest frame, or None if nothing new."""
        with self._lock:
            item, self._latest = self._latest, None
        return item

    def stop(self) -> None:
        self._stop = True

    def _open(self):
        kind, value = self.source_spec
        if kind == "camera":
            return WebcamSource(int(value) if value.isdigit() else value)
        return VideoFileSource(value)

    def run(self) -> None:
        s = self.settings
        try:
            src = self._open()
        except Exception as e:  # noqa: BLE001 - show any open error to the user
            self.failed.emit(str(e))
            return
        is_file = self.source_spec[0] == "file"
        proc = LiveProcessor(s.method, s.window_s, update_every_s=0.25)
        mag = PulseMagnifier(s.amplification)
        self.status.emit("running")
        wall0 = time.monotonic()
        try:
            with src, FaceRoiExtractor() as ex:
                for img, t in src:
                    if self._stop:
                        break
                    proc.method, proc.window_s = s.method, s.window_s  # live-adjustable
                    r = ex.process(img, t)
                    state = proc.push(t, r.rgb, r.face_found)
                    if s.overlay:
                        mag.amplification = s.amplification
                        view = mag.apply(img, t, r.landmarks)
                    else:
                        mag.reset()
                        view = img
                    if s.show_rois and r.face_found:
                        view = draw_rois(view, r, boxes=False)
                    rgb = cv2.cvtColor(view, cv2.COLOR_BGR2RGB)
                    h, w = rgb.shape[:2]
                    qimg = QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()
                    self.frames += 1
                    with self._lock:
                        self._latest = (qimg, copy.deepcopy(state))
                    self.frame_ready.emit()
                    if is_file and s.realtime:
                        lag = t - (time.monotonic() - wall0)
                        if lag > 0:
                            time.sleep(lag)
        except Exception as e:  # noqa: BLE001
            self.failed.emit(str(e))
            return
        self.status.emit("stopped" if self._stop else "finished")


class VideoView(QLabel):
    def __init__(self):
        super().__init__()
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(480, 360)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._img: QImage | None = None
        self.setStyleSheet(f"background: #08090d; border-radius: 14px; color: {MUTED};")
        self.setText("Choose a camera or a video file, then press Start")

    def set_image(self, img: QImage) -> None:
        self._img = img
        self._refresh()

    def resizeEvent(self, e):  # noqa: N802 - Qt API
        self._refresh()
        super().resizeEvent(e)

    def _refresh(self) -> None:
        if self._img is not None:
            pm = QPixmap.fromImage(self._img).scaled(self.size(), Qt.AspectRatioMode.KeepAspectRatio,
                                                     Qt.TransformationMode.SmoothTransformation)
            self.setPixmap(pm)


class Waveform(QWidget):
    """Smooth pulse waveform with a soft gradient fill."""

    def __init__(self):
        super().__init__()
        self.wave: np.ndarray | None = None
        self.setMinimumHeight(120)

    def set_wave(self, wave: np.ndarray | None) -> None:
        self.wave = wave
        self.update()

    def paintEvent(self, _):  # noqa: N802 - Qt API
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = QRectF(self.rect()).adjusted(12, 12, -12, -12)
        p.setPen(QPen(QColor("#232736"), 1))
        for k in range(1, 4):
            y = r.top() + k * r.height() / 4
            p.drawLine(QPointF(r.left(), y), QPointF(r.right(), y))
        if self.wave is None or len(self.wave) < 2:
            p.setPen(QColor(MUTED))
            p.drawText(r, Qt.AlignmentFlag.AlignCenter, "pulse waveform appears after ~10 s")
            return
        v = self.wave - np.median(self.wave)
        scale = np.percentile(np.abs(v), 98) or 1.0
        v = np.clip(v / scale, -1, 1)
        xs = r.left() + np.linspace(0, r.width(), len(v))
        ys = r.center().y() - v * (r.height() / 2 - 4)
        path = QPainterPath(QPointF(xs[0], ys[0]))
        for x, y in zip(xs[1:], ys[1:]):
            path.lineTo(QPointF(x, y))
        fill = QPainterPath(path)
        fill.lineTo(QPointF(xs[-1], r.bottom()))
        fill.lineTo(QPointF(xs[0], r.bottom()))
        fill.closeSubpath()
        g = QLinearGradient(0, r.top(), 0, r.bottom())
        c = QColor(ACCENT)
        c.setAlpha(70)
        g.setColorAt(0, c)
        c.setAlpha(0)
        g.setColorAt(1, c)
        p.fillPath(fill, g)
        p.setPen(QPen(QColor(ACCENT), 2.2))
        p.drawPath(path)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("rPPG · heart rate from video")
        self.resize(1200, 760)
        self.settings = Settings()
        self.engine: Engine | None = None
        self.file_path: str | None = None
        self.last_state = None

        root = QWidget(objectName="root")
        self.setCentralWidget(root)
        lay = QHBoxLayout(root)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        lay.addWidget(self._build_sidebar())
        lay.addWidget(self._build_main(), 1)
        self.setStyleSheet(STYLE)
        self._refresh_cameras()

    # ---------------------------------------------------------------- layout
    def _section(self, text: str) -> QLabel:
        return QLabel(text.upper(), objectName="section")

    def _build_sidebar(self) -> QWidget:
        side = QFrame(objectName="sidebar")
        side.setFixedWidth(290)
        v = QVBoxLayout(side)
        v.setContentsMargins(20, 22, 20, 18)
        v.setSpacing(6)
        v.addWidget(QLabel("rPPG", objectName="title"))
        v.addWidget(QLabel("Heart rate from facial video", objectName="subtitle"))

        v.addWidget(self._section("Source"))
        self.rb_camera = QRadioButton("Camera")
        self.rb_file = QRadioButton("Video file")
        grp = QButtonGroup(self)
        grp.addButton(self.rb_camera)
        grp.addButton(self.rb_file)
        v.addWidget(self.rb_camera)
        row = QHBoxLayout()
        self.cb_camera = QComboBox()
        btn_refresh = QPushButton("⟳")
        btn_refresh.setFixedWidth(36)
        btn_refresh.setToolTip("Rescan cameras")
        btn_refresh.clicked.connect(self._refresh_cameras)
        row.addWidget(self.cb_camera, 1)
        row.addWidget(btn_refresh)
        v.addLayout(row)
        v.addWidget(self.rb_file)
        row = QHBoxLayout()
        self.lbl_file = QLabel("no file selected", objectName="meta")
        self.lbl_file.setMinimumWidth(10)
        btn_browse = QPushButton("Browse…")
        btn_browse.clicked.connect(self._browse)
        row.addWidget(self.lbl_file, 1)
        row.addWidget(btn_browse)
        v.addLayout(row)
        self.chk_realtime = QCheckBox("Play files in real time")
        self.chk_realtime.setChecked(True)
        self.chk_realtime.toggled.connect(lambda b: setattr(self.settings, "realtime", b))
        v.addWidget(self.chk_realtime)

        v.addWidget(self._section("Processing"))
        row = QHBoxLayout()
        row.addWidget(QLabel("Method"))
        self.cb_method = QComboBox()
        for m in ("pos", "chrom", "green"):
            if m in METHODS:
                self.cb_method.addItem(m.upper(), m)
        self.cb_method.currentIndexChanged.connect(
            lambda _: setattr(self.settings, "method", self.cb_method.currentData()))
        row.addWidget(self.cb_method, 1)
        v.addLayout(row)
        self.lbl_window = QLabel(f"Window {DEFAULT_WINDOW_S:.0f} s", objectName="meta")
        self.lbl_window.setToolTip("Seconds of signal per heart-rate estimate: longer is steadier, shorter reacts faster")
        v.addWidget(self.lbl_window)
        self.sl_window = QSlider(Qt.Orientation.Horizontal)
        self.sl_window.setRange(int(MIN_WINDOW_S), int(MAX_WINDOW_S))
        self.sl_window.setValue(int(DEFAULT_WINDOW_S))
        self.sl_window.valueChanged.connect(self._set_window)
        v.addWidget(self.sl_window)

        v.addWidget(self._section("Display"))
        self.chk_overlay = QCheckBox("Show pulse on the face")
        self.chk_overlay.setToolTip("Amplifies the real per-pixel colour change caused by each heartbeat")
        self.chk_overlay.toggled.connect(self._toggle_overlay)
        v.addWidget(self.chk_overlay)
        row = QHBoxLayout()
        self.lbl_amp = QLabel("Amplification 100×", objectName="meta")
        row.addWidget(self.lbl_amp)
        v.addLayout(row)
        self.sl_amp = QSlider(Qt.Orientation.Horizontal)
        self.sl_amp.setRange(20, 300)
        self.sl_amp.setValue(100)
        self.sl_amp.valueChanged.connect(self._set_amp)
        self.sl_amp.setEnabled(False)
        v.addWidget(self.sl_amp)
        self.chk_rois = QCheckBox("Show skin regions")
        self.chk_rois.setChecked(True)
        self.chk_rois.toggled.connect(lambda b: setattr(self.settings, "show_rois", b))
        v.addWidget(self.chk_rois)

        v.addStretch(1)
        self.btn_start = QPushButton("Start", objectName="primary")
        self.btn_start.clicked.connect(self._start_stop)
        v.addWidget(self.btn_start)
        foot = QLabel("Not a medical device. For research and learning only.", objectName="footer")
        foot.setWordWrap(True)
        v.addWidget(foot)
        return side

    def _build_main(self) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(20, 20, 20, 20)
        v.setSpacing(16)
        self.video = VideoView()
        v.addWidget(self.video, 1)

        bottom = QHBoxLayout()
        bottom.setSpacing(16)
        wave_card = QFrame(objectName="card")
        wl = QVBoxLayout(wave_card)
        wl.setContentsMargins(16, 12, 16, 8)
        wl.addWidget(QLabel("PULSE", objectName="section"))
        self.wave = Waveform()
        wl.addWidget(self.wave)
        bottom.addWidget(wave_card, 1)

        hr_card = QFrame(objectName="card")
        hr_card.setFixedWidth(260)
        hl = QVBoxLayout(hr_card)
        hl.setContentsMargins(20, 12, 20, 14)
        hl.addWidget(QLabel("HEART RATE", objectName="section"))
        row = QHBoxLayout()
        self.lbl_bpm = QLabel("--", objectName="bpm")
        row.addWidget(self.lbl_bpm)
        unit = QLabel("bpm", objectName="unit")
        unit.setAlignment(Qt.AlignmentFlag.AlignBottom)
        row.addWidget(unit)
        row.addStretch(1)
        hl.addLayout(row)
        self.lbl_quality = QLabel("—", objectName="meta")
        self.lbl_meta = QLabel("idle", objectName="meta")
        hl.addWidget(self.lbl_quality)
        hl.addWidget(self.lbl_meta)
        hl.addStretch(1)
        bottom.addWidget(hr_card)
        v.addLayout(bottom)
        return w

    # --------------------------------------------------------------- actions
    def _refresh_cameras(self) -> None:
        self.cb_camera.clear()
        cams = list_cameras()
        for dev, name in cams:
            self.cb_camera.addItem(f"{name}  ({dev})", dev)
        has = bool(cams)
        self.rb_camera.setEnabled(has)
        self.cb_camera.setEnabled(has)
        if not has:
            self.cb_camera.addItem("No camera found")
            self.rb_file.setChecked(True)
        elif not self.rb_file.isChecked():
            self.rb_camera.setChecked(True)

    def _browse(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Choose a video", str(Path.cwd()),
                                              "Videos (*.avi *.mp4 *.mkv *.mov *.webm);;All files (*)")
        if path:
            self.set_file(path)

    def set_file(self, path: str) -> None:
        self.file_path = path
        pth = Path(path)
        self.lbl_file.setText(f"{pth.parent.name}/{pth.name}" if pth.parent.name else pth.name)
        self.lbl_file.setToolTip(path)
        self.rb_file.setChecked(True)

    def _toggle_overlay(self, on: bool) -> None:
        self.settings.overlay = on
        self.sl_amp.setEnabled(on)

    def _set_window(self, v: int) -> None:
        self.settings.window_s = float(v)
        self.lbl_window.setText(f"Window {v} s")

    def _set_amp(self, v: int) -> None:
        self.settings.amplification = float(v)
        self.lbl_amp.setText(f"Amplification {v}×")

    def _start_stop(self) -> None:
        if self.engine is not None and self.engine.isRunning():
            self.stop()
        else:
            self.start()

    def start(self) -> bool:
        if self.rb_file.isChecked():
            if not self.file_path:
                QMessageBox.information(self, "No file", "Choose a video file first.")
                return False
            spec = ("file", self.file_path)
        else:
            dev = self.cb_camera.currentData()
            if not dev:
                QMessageBox.information(self, "No camera", "No camera found. Choose a video file instead.")
                return False
            spec = ("camera", dev)
        self.engine = Engine(spec, self.settings)
        self.engine.frame_ready.connect(self._on_frame)
        self.engine.status.connect(self._on_status)
        self.engine.failed.connect(self._on_failed)
        self.engine.finished.connect(self._on_thread_done)
        self.lbl_bpm.setText("--")
        self.wave.set_wave(None)
        self.engine.start()
        self._set_running(True)
        return True

    def stop(self) -> None:
        if self.engine is not None:
            self.engine.stop()
            self.engine.wait(5000)

    def _set_running(self, running: bool) -> None:
        self.btn_start.setText("Stop" if running else "Start")
        self.btn_start.setProperty("running", "true" if running else "false")
        self.btn_start.style().unpolish(self.btn_start)
        self.btn_start.style().polish(self.btn_start)

    # ---------------------------------------------------------------- slots
    def _on_frame(self) -> None:
        item = self.engine.take_latest() if self.engine is not None else None
        if item is None:  # already drawn (frames arriving faster than the UI) or engine gone
            return
        img, state = item
        self.last_state = state
        self.video.set_image(img)
        if state.bpm is not None:
            self.lbl_bpm.setText(f"{state.bpm:.0f}")
            label, color = snr_quality(state.snr_db)
            self.lbl_quality.setText(f"<span style='color:{color}'>●</span> {label} "
                                     f"<span style='color:{MUTED}'>({state.snr_db:.1f} dB)</span>")
            self.wave.set_wave(state.wave)
        else:
            self.lbl_bpm.setText("--")
            self.lbl_quality.setText("warming up…" if state.face else "no face detected")
        self.lbl_meta.setText(f"{self.settings.method.upper()} · {state.fps:4.1f} fps · "
                              f"{state.buffered_s:4.1f}/{self.settings.window_s:.0f} s buffered")

    def _on_status(self, s: str) -> None:
        if s == "finished":
            self.lbl_meta.setText(self.lbl_meta.text() + " · end of file")

    def _on_failed(self, msg: str) -> None:
        QMessageBox.critical(self, "Error", msg)

    def _on_thread_done(self) -> None:
        self._set_running(False)

    def closeEvent(self, e):  # noqa: N802 - Qt API
        self.stop()
        super().closeEvent(e)


def main(argv: list[str] | None = None, file: str | None = None) -> int:
    app = QApplication.instance() or QApplication(sys.argv if argv is None else argv)
    app.setFont(QFont(app.font().family(), 10))
    win = MainWindow()
    if file:
        win.set_file(file)
    win.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
