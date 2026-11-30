"""Real-time colour magnification of the pulse on the face.

A lightweight Eulerian-style colour magnifier (after Wu et al., "Eulerian
Video Magnification for Revealing Subtle Changes in the World", SIGGRAPH 2012):

1. The face is warped to a canonical, face-aligned crop using three landmarks,
   so each crop pixel stays on the same patch of skin while the head moves.
2. The crop is downscaled to a coarse grid using skin pixels only (spatial
   low-pass; background and hair in a cell are ignored), and every cell is band-passed in
   time to the heart-rate band: a 2nd-order low-pass at the upper cut-off minus
   a 1st-order low-pass at the lower one, using the real frame intervals.
3. Each cell's band-passed RGB is normalised by its own DC level and reduced to
   one chrominance pulse value: green minus the mean of the three channels.
   Brightness changes from motion or lighting affect all channels equally and
   cancel (the same idea CHROM/POS rely on); blood volume does not, because
   blood absorbs green most.
4. That value is amplified, upscaled, warped back and shown as a shift along a
   fixed "blood" colour direction (redder when blood volume rises) inside a
   feathered skin mask (face oval minus eyes, brows and mouth).

What you see is the actual per-pixel pulse signal, greatly amplified, drawn in
one colour direction (amplifying raw RGB per channel mostly shows rainbow
noise). It is a visualisation only and is not used for the heart-rate estimate.
"""

from __future__ import annotations

import cv2
import numpy as np

from .signal import HR_BAND_HZ

# Face Mesh landmark indices
FACE_OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377,
             152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]
LEFT_EYE = [263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466]
RIGHT_EYE = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
LEFT_BROW = [276, 283, 282, 295, 285, 300, 293, 334, 296, 336]
RIGHT_BROW = [46, 53, 52, 65, 55, 70, 63, 105, 66, 107]
LIPS = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185]
EXCLUDE = [LEFT_EYE, RIGHT_EYE, LEFT_BROW, RIGHT_BROW, LIPS]

# Alignment: right-eye outer corner, left-eye outer corner, chin -> canonical crop
ALIGN_IDX = [33, 263, 152]
CROP_W, CROP_H = 160, 192
ALIGN_DST = np.float32([[40, 70], [120, 70], [80, 180]])


def skin_mask(shape: tuple[int, int], landmarks: np.ndarray, feather: int = 9,
              inset: float = 0.08) -> np.ndarray:
    """Float mask in [0, 1]: face oval minus eyes, brows and mouth, feathered.

    The mask is shrunk by `inset` x face width so cells straddling the face
    outline (which mix in background and light up with any head motion) are
    left out."""
    h, w = shape
    m = np.zeros((h, w), np.uint8)
    cv2.fillPoly(m, [cv2.convexHull(landmarks[FACE_OVAL].astype(np.int32))], 255)
    for idx in EXCLUDE:
        cv2.fillPoly(m, [cv2.convexHull(landmarks[idx].astype(np.int32))], 0)
    # shrink the outline and grow the holes (eyelids, lip edges), scaled to face size
    face_w = float(np.ptp(landmarks[FACE_OVAL, 0]))
    k = max(5, int(round(inset * face_w))) | 1
    m = cv2.erode(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    k = feather | 1
    return cv2.GaussianBlur(m, (k, k), 0).astype(np.float32) / 255.0


class PulseMagnifier:
    """Stateful per-frame colour magnifier. Call `apply(frame, t, landmarks)`."""

    # BGR direction of the displayed change when blood volume rises: redder, less green/blue
    TINT_BGR = np.float32([-0.45, -0.75, 0.5])
    DISPLAY_GAIN = 200.0  # pixel levels per unit relative chrominance per unit amplification

    def __init__(self, amplification: float = 100.0, band: tuple[float, float] = HR_BAND_HZ,
                 grid: tuple[int, int] = (12, 14), warmup_s: float = 1.5):
        self.amplification = amplification
        self.band = band
        self.grid = grid  # (w, h) of the downscaled crop: the spatial low-pass
        self.warmup_s = warmup_s
        self.reset()

    def reset(self) -> None:
        self._lo_fast = None  # 2nd-order low-pass at the high cut-off (two cascaded stages)
        self._lo_fast2 = None
        self._lo_slow = None  # follows up to the low cut-off
        self._t_prev = None
        self._t_start = None
        self._ms = None  # per-cell running mean square of the pulse value
        self._t_prev_out = None

    def _alpha(self, f_c: float, dt: float) -> float:
        return float(1.0 - np.exp(-2.0 * np.pi * f_c * dt))

    def band_signal(self, small: np.ndarray, t: float) -> np.ndarray:
        """Advance the temporal filters with a new downscaled crop; return band-passed values."""
        small = small.astype(np.float32)
        if self._lo_fast is None or self._t_prev is None or t <= self._t_prev:
            self._lo_fast = small.copy()
            self._lo_fast2 = small.copy()
            self._lo_slow = small.copy()
            self._t_prev = t
            self._t_start = t
            return np.zeros_like(small)
        dt = min(t - self._t_prev, 0.25)
        self._t_prev = t
        a_hi = self._alpha(self.band[1], dt)
        self._lo_fast += a_hi * (small - self._lo_fast)
        self._lo_fast2 += a_hi * (self._lo_fast - self._lo_fast2)
        self._lo_slow += self._alpha(self.band[0], dt) * (small - self._lo_slow)
        return self._lo_fast2 - self._lo_slow

    def _suppress_outliers(self, pulse: np.ndarray, weight: np.ndarray, t: float,
                           tau_s: float = 2.0, k: float = 2.0) -> np.ndarray:
        """Scale down cells whose recent pulse energy is far above the face's typical cell.

        A real pulse is roughly uniform over the skin; cells that swing much more
        are dominated by motion at the face edge, hair, or shading."""
        sq = pulse.astype(np.float32) ** 2
        dt = 1.0 / 30 if self._t_prev is None else max(1e-3, min(0.25, t - (self._t_prev_out or t)))
        self._t_prev_out = t
        if self._ms is None or self._ms.shape != sq.shape:
            self._ms = sq.copy()
        else:
            self._ms += (1.0 - np.exp(-dt / tau_s)) * (sq - self._ms)
        rms = np.sqrt(self._ms)
        valid = weight > 0.6
        if valid.sum() < 4:
            return pulse
        typical = float(np.median(rms[valid])) + 1e-9
        scale = np.minimum(1.0, k * typical / np.maximum(rms, 1e-12))
        # instantaneous cap for sudden jumps (head motion) the running average has not caught up with
        cap = 1.5 * k * typical
        return np.clip(pulse * scale, -cap, cap)

    def chroma_pulse(self, band: np.ndarray) -> np.ndarray:
        """(h, w, 3) band-passed BGR -> (h, w) relative chrominance pulse.

        Negative when blood volume rises (green is absorbed most)."""
        dc = np.maximum(self._lo_slow, 1.0)
        rel = band / dc
        pulse = (rel[..., 1] - rel.mean(axis=2)).astype(np.float32)
        return cv2.GaussianBlur(pulse, (3, 3), 0)  # mild spatial smoothing across cells

    def apply(self, frame: np.ndarray, t: float, landmarks: np.ndarray | None) -> np.ndarray:
        """Return a copy of `frame` with the pulse colour change amplified on the skin."""
        if landmarks is None:
            self.reset()
            return frame.copy()
        M = cv2.getAffineTransform(landmarks[ALIGN_IDX].astype(np.float32), ALIGN_DST)
        h, w = frame.shape[:2]
        mask = skin_mask((h, w), landmarks)
        crop = cv2.warpAffine(frame, M, (CROP_W, CROP_H), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
        mcrop = cv2.warpAffine(mask, M, (CROP_W, CROP_H), flags=cv2.INTER_LINEAR)
        # skin-only cell averages: background or hair inside a cell must not leak in
        weight = cv2.resize(mcrop, self.grid, interpolation=cv2.INTER_AREA)
        skin_sum = cv2.resize(crop * mcrop[..., None], self.grid, interpolation=cv2.INTER_AREA)
        plain = cv2.resize(crop, self.grid, interpolation=cv2.INTER_AREA)
        small = np.where(weight[..., None] > 1e-3, skin_sum / np.maximum(weight, 1e-3)[..., None], plain)
        band = self.band_signal(small, t)
        pulse = self.chroma_pulse(band) * np.clip((weight - 0.45) / 0.4, 0.0, 1.0)  # fade out mostly-non-skin cells
        pulse = self._suppress_outliers(pulse, weight, t)
        # fade in while the filters settle, to avoid a flash on start
        ramp = min(1.0, (t - self._t_start) / self.warmup_s) if self.warmup_s > 0 else 1.0
        amp = (-pulse) * (self.amplification * self.DISPLAY_GAIN * ramp)  # + = more blood
        up = cv2.resize(amp.astype(np.float32), (CROP_W, CROP_H), interpolation=cv2.INTER_CUBIC)
        back = cv2.warpAffine(up, M, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        out = frame.astype(np.float32) + (back * mask)[..., None] * self.TINT_BGR
        return np.clip(out, 0, 255).astype(np.uint8)
