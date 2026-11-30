"""Live view: video with ROI boxes, rolling pulse waveform and bpm.

`LiveProcessor` keeps a rolling buffer of (timestamp, RGB) samples and
re-runs the same `pipeline.analyze` used for files on that buffer, so live
and offline processing are identical. `render` draws a frame (pure function,
testable headless); `run_live` drives any FrameSource and shows a window.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

from .hr import MIN_WINDOW_S
from .pipeline import DEFAULT_FS, DEFAULT_WINDOW_S, Analysis, analyze
from .roi import ROI_LANDMARKS, FaceRoiExtractor, RoiResult, Traces, draw_rois
from .sources import FrameSource

PANEL_H = 160
WAVE_SECONDS = 8.0


@dataclass
class LiveState:
    bpm: float | None = None
    snr_db: float | None = None
    buffered_s: float = 0.0
    wave: np.ndarray | None = None  # last WAVE_SECONDS of pulse
    fps: float = 0.0
    face: bool = False


class LiveProcessor:
    """Rolling-buffer HR estimation with the shared offline pipeline."""

    def __init__(self, method: str = "pos", window_s: float = DEFAULT_WINDOW_S, fs: float = DEFAULT_FS,
                 update_every_s: float = 1.0):
        self.method, self.window_s, self.fs = method, window_s, fs
        self.update_every_s = update_every_s
        self.t: deque[float] = deque()
        self.rgb: deque[np.ndarray] = deque()
        self.state = LiveState()
        self._last_update = -np.inf
        self.last_analysis: Analysis | None = None

    def push(self, t: float, rgb: np.ndarray, face: bool) -> LiveState:
        self.t.append(t)
        self.rgb.append(np.asarray(rgb, dtype=np.float64))
        while self.t and t - self.t[0] > self.window_s:  # keep exactly one HR window
            self.t.popleft()
            self.rgb.popleft()
        s = self.state
        s.face = face
        if len(self.t) > 1:
            span = self.t[-1] - self.t[0]
            s.buffered_s = span
            s.fps = (len(self.t) - 1) / span if span > 0 else 0.0
        if t - self._last_update >= self.update_every_s:
            self._last_update = t
            self._update()
        return s

    def _update(self) -> None:
        s = self.state
        rgb = np.array(self.rgb)
        valid = np.isfinite(rgb).all(axis=1)
        if s.buffered_s < MIN_WINDOW_S or valid.mean() < 0.7:
            s.bpm = s.snr_db = None  # warming up, or face lost too often
            return
        a = analyze(np.array(self.t), rgb, method=self.method, fs=self.fs, window_s=self.window_s)
        self.last_analysis = a
        s.bpm, s.snr_db = a.hr_bpm[-1], a.hr_snr_db[-1]
        n = int(WAVE_SECONDS * self.fs)
        s.wave = a.pulse[-n:]


def _draw_wave(panel: np.ndarray, wave: np.ndarray | None, x0: int, y0: int, w: int, h: int) -> None:
    cv2.rectangle(panel, (x0, y0), (x0 + w, y0 + h), (60, 60, 60), 1)
    if wave is None or len(wave) < 2:
        return
    v = wave - np.median(wave)
    scale = np.percentile(np.abs(v), 98) or 1.0
    ys = y0 + h / 2 - np.clip(v / scale, -1, 1) * (h / 2 - 4)
    xs = x0 + np.linspace(0, w, len(v))
    pts = np.column_stack([xs, ys]).round().astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(panel, [pts], False, (80, 220, 80), 2, cv2.LINE_AA)


def render(frame: np.ndarray, roi: RoiResult | None, state: LiveState, method: str) -> np.ndarray:
    """Video with ROI boxes on top, waveform + bpm panel below."""
    top = draw_rois(frame, roi) if roi is not None and roi.face_found else frame.copy()
    h, w = top.shape[:2]
    panel = np.full((PANEL_H, w, 3), 20, np.uint8)
    text_w = 230
    _draw_wave(panel, state.wave, 10, 10, w - text_w - 20, PANEL_H - 20)
    x = w - text_w
    if state.bpm is not None:
        cv2.putText(panel, f"{state.bpm:5.1f}", (x, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.8, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(panel, "bpm", (x + 165, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 1, cv2.LINE_AA)
        snr = f"SNR {state.snr_db:.1f} dB" if state.snr_db is not None else ""
        cv2.putText(panel, snr, (x, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1, cv2.LINE_AA)
    else:
        msg = f"warming up {state.buffered_s:4.1f}/{MIN_WINDOW_S:.0f} s" if state.face else "no face"
        cv2.putText(panel, msg, (x, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 1, cv2.LINE_AA)
    cv2.putText(panel, f"{method}  {state.fps:4.1f} fps", (x, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (180, 180, 180), 1, cv2.LINE_AA)
    if not state.face:
        cv2.putText(top, "NO FACE", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2, cv2.LINE_AA)
    cv2.putText(top, "not a medical device", (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1,
                cv2.LINE_AA)
    return np.vstack([top, panel])


def run_live(source: FrameSource, method: str = "pos", window_s: float = DEFAULT_WINDOW_S,
             fs: float = DEFAULT_FS, show: bool = True, realtime: bool = False,
             max_seconds: float | None = None, on_render=None, title: str = "rPPG") -> tuple[Traces, LiveProcessor]:
    """Process a frame source live. Returns the whole session's traces.

    realtime: pace playback by the frame timestamps (for video files used as a
    stand-in for a camera). on_render(image, state) is called per frame.
    """
    proc = LiveProcessor(method, window_s, fs)
    ts, rgbs, found = [], [], []
    per: dict[str, list] = {}
    wall0 = time.monotonic()
    with FaceRoiExtractor() as ex:
        for img, t in source:
            if max_seconds is not None and t > max_seconds:
                break
            r = ex.process(img, t)
            ts.append(t)
            rgbs.append(r.rgb)
            found.append(r.face_found)
            for n in ROI_LANDMARKS:
                per.setdefault(n, []).append(r.rgb_per_roi.get(n, np.full(3, np.nan)))
            state = proc.push(t, r.rgb, r.face_found)
            out = render(img, r, state, method)
            if on_render is not None:
                on_render(out, state)
            if realtime:
                lag = t - (time.monotonic() - wall0)
                if lag > 0:
                    time.sleep(lag)
            if show:
                cv2.imshow(title, out)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
    if show:
        cv2.destroyAllWindows()
    n = len(ts)
    traces = Traces(np.asarray(ts, float), np.asarray(rgbs, float).reshape(-1, 3),
                    {k: np.asarray(v, float).reshape(-1, 3) for k, v in per.items()},
                    np.asarray(found, bool))
    return traces, proc
