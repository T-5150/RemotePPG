"""Frame sources that yield (frame, timestamp) pairs.

Webcam and video-file input share this interface so the downstream pipeline
is identical. Timestamps are real (not assumed from a nominal fps), in seconds
relative to the first yielded frame. Webcam frame rates vary, so downstream
code resamples to a uniform rate.
"""

from __future__ import annotations

import sys
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Callable, Iterator, NamedTuple

import cv2
import numpy as np


class Frame(NamedTuple):
    image: np.ndarray  # BGR uint8, shape (H, W, 3)
    timestamp: float  # seconds since first frame


class FrameSource(ABC):
    """Iterable source of `Frame(image, timestamp)`. Use as a context manager."""

    @abstractmethod
    def __iter__(self) -> Iterator[Frame]: ...

    @abstractmethod
    def close(self) -> None: ...

    @property
    @abstractmethod
    def nominal_fps(self) -> float:
        """Reported fps (informational only; never use it for timing)."""

    def __enter__(self) -> "FrameSource":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


class VideoFileSource(FrameSource):
    """Reads a video file. Timestamps come from the container's presentation
    times (CAP_PROP_POS_MSEC); if they are unavailable or not increasing, it
    falls back to frame_index / fps.
    """

    def __init__(self, path: str | Path):
        self.path = Path(path)
        if not self.path.is_file():
            raise FileNotFoundError(self.path)
        self._cap = cv2.VideoCapture(str(self.path))
        if not self._cap.isOpened():
            raise RuntimeError(f"OpenCV could not open video: {self.path}")
        fps = self._cap.get(cv2.CAP_PROP_FPS)
        self._fps = float(fps) if fps and fps > 0 else 30.0

    @property
    def nominal_fps(self) -> float:
        return self._fps

    def __iter__(self) -> Iterator[Frame]:
        t0: float | None = None
        last = -np.inf
        use_pts = True
        idx = 0
        while True:
            ok, img = self._cap.read()
            if not ok or img is None:
                break
            fallback = idx / self._fps
            if use_pts:
                pts = self._cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
                if t0 is None:
                    t0 = pts
                t = pts - t0
                if idx > 0 and t <= last:
                    use_pts = False  # broken PTS: switch to fps-based timing for good
                    t = fallback
            else:
                t = fallback
            if t <= last:
                t = last + 1.0 / self._fps
            last = t
            idx += 1
            yield Frame(img, float(t))

    def close(self) -> None:
        self._cap.release()


def camera_backend() -> int:
    """OpenCV capture backend for this platform."""
    if sys.platform.startswith("linux"):
        return cv2.CAP_V4L2
    if sys.platform == "win32":
        return cv2.CAP_DSHOW  # opens faster and honours resolution/fps requests more reliably than MSMF
    if sys.platform == "darwin":
        return cv2.CAP_AVFOUNDATION
    return cv2.CAP_ANY


def _camera_help() -> str:
    if sys.platform.startswith("linux"):
        return "Check `v4l2-ctl --list-devices` and that your user is in the 'video' group."
    if sys.platform == "win32":
        return "Check that no other app is using the camera and that camera access is allowed in Windows privacy settings."
    return "Check that the camera is connected and not used by another app."


class WebcamSource(FrameSource):
    """Live camera via V4L2. Each frame is stamped with a monotonic clock at the
    moment `read()` returns.

    `capture_factory` and `clock` are injectable for testing.
    """

    def __init__(
        self,
        device: int | str = 0,
        width: int | None = 640,
        height: int | None = 480,
        fps: float | None = 30,
        max_frames: int | None = None,
        capture_factory: Callable[[], cv2.VideoCapture] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.device = device
        self.max_frames = max_frames
        self._clock = clock
        if capture_factory is None:
            self._cap = cv2.VideoCapture(device, camera_backend())
        else:
            self._cap = capture_factory()
        if not self._cap.isOpened():
            raise RuntimeError(
                f"Could not open camera {device!r}. {_camera_help()}"
            )
        if width:
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        if height:
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        if fps:
            self._cap.set(cv2.CAP_PROP_FPS, fps)
        reported = self._cap.get(cv2.CAP_PROP_FPS)
        self._fps = float(reported) if reported and reported > 0 else float(fps or 30)

    @property
    def nominal_fps(self) -> float:
        return self._fps

    def __iter__(self) -> Iterator[Frame]:
        t0: float | None = None
        n = 0
        while self.max_frames is None or n < self.max_frames:
            ok, img = self._cap.read()
            now = self._clock()
            if not ok or img is None:
                break
            if t0 is None:
                t0 = now
            n += 1
            yield Frame(img, float(now - t0))

    def close(self) -> None:
        self._cap.release()
