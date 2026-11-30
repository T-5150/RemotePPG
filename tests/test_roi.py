import urllib.request
from pathlib import Path

import cv2
import numpy as np
import pytest

from rppg.roi import (
    DEFAULT_MODEL_PATH,
    ROI_LANDMARKS,
    FaceRoiExtractor,
    Traces,
    draw_rois,
    extract_traces,
    mean_rgb,
    roi_polygons,
)
from rppg.sources import VideoFileSource

SAMPLE_URL = "https://storage.googleapis.com/mediapipe-assets/portrait.jpg"
SAMPLE = Path(__file__).resolve().parents[1] / "data" / "samples" / "portrait.jpg"


# ---------- pure geometry / colour (no model needed) ----------

def test_mean_rgb_exact_and_channel_order():
    img = np.zeros((100, 100, 3), np.uint8)
    img[:, :50] = (10, 20, 30)  # BGR
    img[:, 50:] = (200, 100, 0)
    polys = {
        "a": np.array([[5, 5], [40, 5], [40, 40], [5, 40]], np.int32),
        "b": np.array([[60, 60], [90, 60], [90, 90], [60, 90]], np.int32),
    }
    per, comb = mean_rgb(img, polys)
    assert per["a"] == pytest.approx([30, 20, 10])  # returned as RGB
    assert per["b"] == pytest.approx([0, 100, 200])
    na, nb = 36 * 36, 31 * 31  # fillPoly includes boundary pixels
    expected = (np.array([30, 20, 10]) * na + np.array([0, 100, 200]) * nb) / (na + nb)
    assert comb == pytest.approx(expected)


def test_mean_rgb_empty_roi_is_nan():
    img = np.zeros((10, 10, 3), np.uint8)
    per, comb = mean_rgb(img, {"off": np.array([[50, 50], [60, 50], [60, 60]], np.int32)})
    assert np.isnan(per["off"]).all() and np.isnan(comb).all()


def test_roi_polygons_use_landmark_indices():
    lm = np.stack([np.arange(478), np.arange(478) * 2], axis=1).astype(float)
    polys = roi_polygons(lm)
    assert set(polys) == set(ROI_LANDMARKS)
    for name, idx in ROI_LANDMARKS.items():
        assert polys[name][:, 0].tolist() == idx


def test_traces_save_load_roundtrip(tmp_path):
    tr = Traces(np.arange(3.0), np.ones((3, 3)), {"forehead": np.zeros((3, 3))}, np.array([1, 0, 1], bool))
    tr.save(tmp_path / "t.npz")
    back = Traces.load(tmp_path / "t.npz")
    assert np.array_equal(back.t, tr.t) and np.array_equal(back.face_found, tr.face_found)
    assert np.array_equal(back.rgb_per_roi["forehead"], tr.rgb_per_roi["forehead"])


# ---------- with the real MediaPipe model ----------

@pytest.fixture(scope="module")
def extractor():
    try:
        ex = FaceRoiExtractor()  # downloads the model if missing
    except Exception as e:  # no network and no cached model
        pytest.skip(f"face model unavailable ({DEFAULT_MODEL_PATH}): {e}")
    yield ex
    ex.close()


@pytest.fixture(scope="module")
def face_image():
    if not SAMPLE.is_file():
        try:
            SAMPLE.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(SAMPLE_URL, SAMPLE)
        except Exception as e:
            pytest.skip(f"sample face image unavailable: {e}")
    img = cv2.imread(str(SAMPLE))
    return cv2.resize(img, (img.shape[1] // 2, img.shape[0] // 2))


def test_no_face_on_blank(extractor):
    r = extractor.process(np.full((240, 320, 3), 128, np.uint8), 0.0)
    assert not r.face_found and np.isnan(r.rgb).all()


def test_rois_on_face_are_skin(extractor, face_image):
    r = extractor.process(face_image, 10.0)
    assert r.face_found
    h, w = face_image.shape[:2]
    boxes = r.bboxes()
    for name, (x, y, bw, bh) in boxes.items():
        assert 0 <= x and 0 <= y and x + bw <= w and y + bh <= h
        assert bw * bh > 100, f"{name} ROI too small"
        R, G, B = r.rgb_per_roi[name]
        assert R > G > B, f"{name} does not look like skin: {(R, G, B)}"
    # anatomy: forehead above both cheeks; subject's left cheek is on image right
    assert boxes["forehead"][1] < min(boxes["left_cheek"][1], boxes["right_cheek"][1])
    assert boxes["left_cheek"][0] > boxes["right_cheek"][0]
    assert draw_rois(face_image, r).shape == face_image.shape


def _lossless_writer(path_stem, fps, size):
    for fourcc, ext in (("FFV1", ".avi"), ("png ", ".avi"), ("MJPG", ".avi")):
        p = path_stem.with_suffix(ext)
        vw = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*fourcc), fps, size)
        if vw.isOpened():
            return vw, p
    pytest.skip("no usable video codec")


def test_extract_traces_recovers_injected_green_pulse(extractor, face_image, tmp_path):
    """End-to-end: video file of a face whose green channel pulses at 1.2 Hz."""
    fps, n, f_hz = 30.0, 90, 1.2
    h, w = face_image.shape[:2]
    vw, path = _lossless_writer(tmp_path / "pulse", fps, (w, h))
    t = np.arange(n) / fps
    pulse = 3.0 * np.sin(2 * np.pi * f_hz * t)
    base = face_image.astype(np.float64)
    for p in pulse:
        img = base.copy()
        img[..., 1] += p  # BGR: index 1 = green
        vw.write(np.clip(img, 0, 255).astype(np.uint8))
    vw.release()

    fresh = FaceRoiExtractor()  # VIDEO mode needs its own timestamp sequence
    with VideoFileSource(path) as src, fresh:
        tr = extract_traces(src, fresh)
    assert len(tr) == n and tr.face_found.all()
    g = tr.rgb[:, 1] - tr.rgb[:, 1].mean()
    r_ = tr.rgb[:, 0] - tr.rgb[:, 0].mean()
    assert np.corrcoef(g, pulse)[0, 1] > 0.95
    assert np.std(g) > 5 * np.std(r_)  # pulse lands in green only
    assert set(tr.rgb_per_roi) == set(ROI_LANDMARKS)


def test_model_path_inside_packaged_app(monkeypatch, tmp_path):
    """In a PyInstaller bundle the model is looked up next to the bundled files."""
    import sys
    from rppg import roi
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(tmp_path), raising=False)
    assert roi._default_model_path() == tmp_path / "models" / "face_landmarker.task"
    monkeypatch.delattr(sys, "frozen")
    assert roi._default_model_path().parts[-2:] == ("models", "face_landmarker.task")
