from pathlib import Path

import cv2
import numpy as np
import pytest
from scipy.signal import welch

from rppg.magnify import PulseMagnifier, skin_mask

SAMPLE = Path(__file__).resolve().parents[1] / "data" / "samples" / "portrait.jpg"


def _fake_landmarks(w=320, h=240):
    """Landmarks placed so the alignment points and face oval form a face-like layout."""
    lm = np.zeros((478, 2))
    cx, cy = w / 2, h / 2
    ang = np.linspace(0, 2 * np.pi, 478, endpoint=False)
    lm[:, 0] = cx + 60 * np.cos(ang)
    lm[:, 1] = cy + 80 * np.sin(ang)
    from rppg.magnify import EXCLUDE
    centres = [(cx + 30, cy - 20), (cx - 30, cy - 20), (cx + 30, cy - 35), (cx - 30, cy - 35), (cx, cy + 45)]
    for idx, (ex, ey) in zip(EXCLUDE, centres):  # eyes, brows, lips as small clusters
        a = np.linspace(0, 2 * np.pi, len(idx), endpoint=False)
        lm[idx, 0] = ex + 6 * np.cos(a)
        lm[idx, 1] = ey + 4 * np.sin(a)
    lm[33] = (cx - 30, cy - 20)
    lm[263] = (cx + 30, cy - 20)
    lm[152] = (cx, cy + 75)
    return lm


def test_magnifier_amplifies_blood_like_pulse_only_on_skin():
    h, w = 240, 320
    lm = _fake_landmarks(w, h)
    mask = skin_mask((h, w), lm)
    assert mask.max() == pytest.approx(1.0) and mask[0, 0] == 0.0
    mag = PulseMagnifier(amplification=100, warmup_s=0)
    pulse = lambda t: -0.02 * np.sin(2 * np.pi * 1.2 * t) * PBV_BGR  # blood absorbs: values drop
    c, k, x = _run(mag, lm, h, w, pulse)
    added = (c - x)[:, 2]  # red channel of what the magnifier added
    assert np.std(added) > 5  # clearly visible
    assert np.abs(k).max() == 0  # nothing added outside the face
    f, pw = welch(added - added.mean(), 30.0, nperseg=128)
    assert f[np.argmax(pw)] == pytest.approx(1.2, abs=0.15)
    # redder when blood volume is high (input green lowest)
    assert np.corrcoef(added, -x[:, 1])[0, 1] > 0.5


def test_band_filter_passes_pulse_and_rejects_dc_and_fast_noise():
    mag = PulseMagnifier()
    fs = 30.0
    t = np.arange(0, 20, 1 / fs)
    sig = 100 + 1.0 * np.sin(2 * np.pi * 1.2 * t) + 1.0 * np.sin(2 * np.pi * 10 * t) + 0.5 * t  # pulse+fast+drift
    out = np.array([mag.band_signal(np.full((2, 2, 3), s), ti)[0, 0, 0] for s, ti in zip(sig, t)])[60:]
    f, p = welch(out, fs, nperseg=256)
    p_pulse = p[np.argmin(abs(f - 1.2))]
    assert p[np.argmin(abs(f - 10))] < 0.05 * p_pulse
    assert abs(out.mean()) < 0.1  # drift / DC removed


PBV_BGR = np.array([0.53, 0.77, 0.33])  # relative pulse strength per channel, BGR order


def _run(mag, lm, h, w, modulation):
    fs = 30.0
    base = np.full((h, w, 3), 120, np.float32)
    center, corner, inputs = [], [], []
    for i in range(300):
        t = i / fs
        frame = base * (1 + modulation(t))
        frame = (frame + np.random.default_rng(i).uniform(-0.5, 0.5, frame.shape)).round()
        frame = np.clip(frame, 0, 255).astype(np.uint8)
        out = mag.apply(frame, t, lm)
        center.append(out[h // 2, w // 2].astype(float))
        corner.append(out[2, 2].astype(float) - frame[2, 2].astype(float))  # what was added
        inputs.append(frame[h // 2, w // 2].astype(float))
    return np.array(center[90:]), np.array(corner[90:]), np.array(inputs[90:])


def test_magnifier_suppresses_brightness_only_flicker():
    """Equal relative change in all channels (lighting/motion) is largely cancelled,
    compared with a blood-like change of the same size."""
    h, w = 240, 320
    lm = _fake_landmarks(w, h)
    wave = lambda t: 0.02 * np.sin(2 * np.pi * 1.2 * t)
    cb, _, xb = _run(PulseMagnifier(amplification=100, warmup_s=0), lm, h, w,
                     lambda t: -wave(t) * PBV_BGR / PBV_BGR.mean())
    cf, _, xf = _run(PulseMagnifier(amplification=100, warmup_s=0), lm, h, w, lambda t: wave(t) * np.ones(3))
    blood = np.std(cb - xb)
    flicker = np.std(cf - xf)
    assert flicker < 0.15 * blood, (flicker, blood)


def test_no_face_returns_frame_and_resets():
    mag = PulseMagnifier()
    frame = np.random.default_rng(0).integers(0, 255, (60, 80, 3), dtype=np.uint8)
    out = mag.apply(frame, 0.0, None)
    assert np.array_equal(out, frame) and out is not frame


@pytest.mark.skipif(not SAMPLE.is_file(), reason="sample face image not downloaded")
def test_magnifier_on_real_landmarks():
    from rppg.roi import FaceRoiExtractor
    img = cv2.imread(str(SAMPLE))
    img = cv2.resize(img, (410, 512))
    with FaceRoiExtractor() as ex:
        r = ex.process(img, 0.0)
    assert r.landmarks is not None and r.landmarks.shape == (478, 2)
    mag = PulseMagnifier(amplification=80, warmup_s=0)
    diffs = []
    for i in range(90):
        t = i / 30
        # 1 % blood-like change plus sensor noise (which dithers 8-bit rounding, as in real cameras)
        rel = 1 - 0.01 * np.sin(2 * np.pi * 1.2 * t) * PBV_BGR
        noise = np.random.default_rng(i).normal(0, 1.0, img.shape)
        f = np.clip(img.astype(np.float32) * rel + noise, 0, 255).astype(np.uint8)
        out = mag.apply(f, t, r.landmarks)
        diffs.append(np.abs(out.astype(int) - f.astype(int)))
    d = np.max(diffs[30:], axis=0).max(axis=2)
    mask = skin_mask(img.shape[:2], r.landmarks)
    assert d[mask > 0.9].mean() > 5  # visibly changed on skin
    assert d[mask == 0].mean() < 0.5  # background untouched
