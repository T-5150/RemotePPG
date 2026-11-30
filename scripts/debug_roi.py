"""Debug ROI + RGB trace extraction on a video file or the webcam.

    uv run python scripts/debug_roi.py path/to/video.avi [--max-frames 600] [--out out/debug]
    uv run python scripts/debug_roi.py --webcam --max-frames 300

Writes rgb_traces.png, roi_overlay.png (a mid-sequence frame with ROIs) and traces.npz.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from rppg.plots import plot_rgb_traces
from rppg.roi import FaceRoiExtractor, draw_rois, extract_traces
from rppg.sources import VideoFileSource, WebcamSource


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("video", nargs="?")
    ap.add_argument("--webcam", action="store_true")
    ap.add_argument("--device", default=0, type=int)
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--out", default="out/debug")
    a = ap.parse_args()
    if not a.webcam and not a.video:
        ap.error("give a video path or --webcam")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    if a.webcam:
        src = WebcamSource(a.device, max_frames=a.max_frames or 300)
    else:
        src = VideoFileSource(a.video)
    snap = {}
    target = (a.max_frames or 300) // 2

    def keep(img, t, r, n=[0]):
        if r.face_found and (n[0] <= target or "img" not in snap):
            snap["img"] = draw_rois(img, r)
        n[0] += 1

    with src, FaceRoiExtractor() as ex:
        tr = extract_traces(src, ex, max_frames=a.max_frames, on_frame=keep)
    tr.save(out / "traces.npz")
    plot_rgb_traces(tr, out / "rgb_traces.png", title=Path(a.video).name if a.video else "webcam")
    if "img" in snap:
        cv2.imwrite(str(out / "roi_overlay.png"), snap["img"])
    print(f"{len(tr)} frames, face in {tr.face_found.mean():.0%}, outputs in {out}/")


if __name__ == "__main__":
    main()
