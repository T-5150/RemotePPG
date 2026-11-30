"""Face landmarks -> forehead and cheek skin ROIs -> per-frame mean RGB.

Uses the MediaPipe Face Mesh model (478 landmarks) through the Tasks API
`FaceLandmarker` in VIDEO mode, which tracks across frames. The same code
path serves webcam and file input: it only consumes `Frame(image, timestamp)`.
"""

from __future__ import annotations

import sys
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/latest/face_landmarker.task"
)
def _default_model_path() -> Path:
    """Bundled model when running as a packaged app, else <repo>/models/."""
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        return Path(sys._MEIPASS) / "models" / "face_landmarker.task"
    return Path(__file__).resolve().parents[2] / "models" / "face_landmarker.task"


DEFAULT_MODEL_PATH = _default_model_path()

# Face Mesh landmark indices (canonical 468/478 topology), ordered as polygons.
# Forehead: band between the hairline row and the row above the eyebrows.
# Cheeks: below the eyes, beside the nose, above the mouth corners.
# "left"/"right" are the subject's own sides.
ROI_LANDMARKS: dict[str, list[int]] = {
    "forehead": [67, 109, 10, 338, 297, 299, 337, 151, 108, 69],
    "left_cheek": [346, 347, 330, 266, 425, 411, 352],
    "right_cheek": [117, 118, 101, 36, 205, 187, 123],
}


def ensure_model(path: str | Path = DEFAULT_MODEL_PATH) -> Path:
    """Return the model path, downloading the official model if missing."""
    path = Path(path)
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(MODEL_URL, tmp)
        tmp.rename(path)
    return path


def roi_polygons(landmarks_px: np.ndarray) -> dict[str, np.ndarray]:
    """Map (478, 2) pixel landmarks to {roi_name: (k, 2) int32 polygon}."""
    return {
        name: np.round(landmarks_px[idx]).astype(np.int32)
        for name, idx in ROI_LANDMARKS.items()
    }


def mean_rgb(image_bgr: np.ndarray, polygons: dict[str, np.ndarray]) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Mean RGB inside each polygon, plus the pixel-weighted mean over all ROIs.

    Returns ({name: (3,) RGB float}, (3,) RGB float). Empty ROIs give NaN.
    """
    h, w = image_bgr.shape[:2]
    per_roi: dict[str, np.ndarray] = {}
    total = np.zeros(3)
    count = 0
    for name, poly in polygons.items():
        mask = np.zeros((h, w), np.uint8)
        cv2.fillPoly(mask, [poly.reshape(-1, 1, 2)], 255)
        sel = mask.astype(bool)
        n = int(sel.sum())
        if n == 0:
            per_roi[name] = np.full(3, np.nan)
            continue
        pix = image_bgr[sel].astype(np.float64)  # (n, 3) BGR
        s = pix.sum(axis=0)[::-1]  # -> RGB
        per_roi[name] = s / n
        total += s
        count += n
    combined = total / count if count else np.full(3, np.nan)
    return per_roi, combined


@dataclass
class RoiResult:
    face_found: bool
    polygons: dict[str, np.ndarray] = field(default_factory=dict)
    rgb_per_roi: dict[str, np.ndarray] = field(default_factory=dict)
    rgb: np.ndarray = field(default_factory=lambda: np.full(3, np.nan))
    landmarks: np.ndarray | None = None  # (478, 2) pixel coordinates, when a face was found

    def bboxes(self) -> dict[str, tuple[int, int, int, int]]:
        """{name: (x, y, w, h)} bounding boxes, for drawing."""
        return {n: tuple(int(v) for v in cv2.boundingRect(p)) for n, p in self.polygons.items()}


class FaceRoiExtractor:
    """Runs FaceLandmarker in VIDEO mode and returns skin ROIs per frame."""

    def __init__(self, model_path: str | Path | None = None, min_confidence: float = 0.5):
        from mediapipe.tasks.python import BaseOptions
        from mediapipe.tasks.python import vision

        model = ensure_model(model_path or DEFAULT_MODEL_PATH)
        opts = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model)),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=min_confidence,
            min_face_presence_confidence=min_confidence,
            min_tracking_confidence=min_confidence,
        )
        self._landmarker = vision.FaceLandmarker.create_from_options(opts)
        self._last_ms = -1

    def landmarks(self, image_bgr: np.ndarray, timestamp: float) -> np.ndarray | None:
        """(478, 2) pixel landmarks of the first face, or None."""
        import mediapipe as mp

        # VIDEO mode requires strictly increasing integer ms timestamps.
        ms = max(int(round(timestamp * 1000)), self._last_ms + 1)
        self._last_ms = ms
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        res = self._landmarker.detect_for_video(mp_img, ms)
        if not res.face_landmarks:
            return None
        h, w = image_bgr.shape[:2]
        return np.array([(p.x * w, p.y * h) for p in res.face_landmarks[0]], dtype=np.float64)

    def process(self, image_bgr: np.ndarray, timestamp: float) -> RoiResult:
        lm = self.landmarks(image_bgr, timestamp)
        if lm is None:
            return RoiResult(face_found=False)
        polys = roi_polygons(lm)
        per_roi, combined = mean_rgb(image_bgr, polys)
        return RoiResult(True, polys, per_roi, combined, lm)

    def close(self) -> None:
        self._landmarker.close()

    def __enter__(self) -> "FaceRoiExtractor":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


@dataclass
class Traces:
    """Raw (non-uniformly sampled) RGB traces. Frames without a face are NaN."""

    t: np.ndarray  # (N,) seconds
    rgb: np.ndarray  # (N, 3) combined ROI mean, RGB order
    rgb_per_roi: dict[str, np.ndarray]  # name -> (N, 3)
    face_found: np.ndarray  # (N,) bool

    def __len__(self) -> int:
        return len(self.t)

    def save(self, path: str | Path) -> None:
        np.savez(path, t=self.t, rgb=self.rgb, face_found=self.face_found,
                 **{f"roi_{k}": v for k, v in self.rgb_per_roi.items()})

    @classmethod
    def load(cls, path: str | Path) -> "Traces":
        d = np.load(path)
        per = {k[4:]: d[k] for k in d.files if k.startswith("roi_")}
        return cls(d["t"], d["rgb"], per, d["face_found"])


def extract_traces(frames: Iterable, extractor: FaceRoiExtractor, max_frames: int | None = None,
                   on_frame=None) -> Traces:
    """Run ROI extraction over any iterable of (image, timestamp).

    `on_frame(image, timestamp, RoiResult)` is an optional per-frame callback
    (used for live display / overlays).
    """
    ts, rgbs, found = [], [], []
    per: dict[str, list] = {n: [] for n in ROI_LANDMARKS}
    for i, (img, t) in enumerate(frames):
        if max_frames is not None and i >= max_frames:
            break
        r = extractor.process(img, t)
        ts.append(t)
        rgbs.append(r.rgb)
        found.append(r.face_found)
        for n in per:
            per[n].append(r.rgb_per_roi.get(n, np.full(3, np.nan)))
        if on_frame is not None:
            on_frame(img, t, r)
    return Traces(
        t=np.asarray(ts, dtype=np.float64),
        rgb=np.asarray(rgbs, dtype=np.float64).reshape(-1, 3),
        rgb_per_roi={n: np.asarray(v, dtype=np.float64).reshape(-1, 3) for n, v in per.items()},
        face_found=np.asarray(found, dtype=bool),
    )


ROI_COLORS_BGR = {"forehead": (0, 255, 255), "left_cheek": (0, 255, 0), "right_cheek": (255, 128, 0)}


def draw_rois(image_bgr: np.ndarray, result: RoiResult, boxes: bool = True) -> np.ndarray:
    """Return a copy of the image with ROI polygons (and bounding boxes) drawn."""
    out = image_bgr.copy()
    for name, poly in result.polygons.items():
        c = ROI_COLORS_BGR.get(name, (255, 255, 255))
        cv2.polylines(out, [poly.reshape(-1, 1, 2)], True, c, 1, cv2.LINE_AA)
        if boxes:
            x, y, w, h = cv2.boundingRect(poly)
            cv2.rectangle(out, (x, y), (x + w, y + h), c, 1)
    return out
