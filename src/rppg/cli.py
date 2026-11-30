"""Command-line interface.

    python -m rppg file <video> [--method pos] [--plots] [--out DIR]
    python -m rppg live [--device 0] [--method pos] [--plots] [--video FILE]
    python -m rppg gui [video]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

from .hr import MAX_WINDOW_S, MIN_WINDOW_S
from .pipeline import DEFAULT_FS, DEFAULT_WINDOW_S, Analysis, analyze
from .roi import FaceRoiExtractor, Traces, draw_rois, extract_traces
from .signal import METHODS
from .sources import FrameSource, VideoFileSource


def traces_from_source(source: FrameSource, max_frames: int | None = None, verbose: bool = True,
                       keep_overlay: bool = False) -> tuple[Traces, np.ndarray | None]:
    """Run face ROI extraction over a frame source. Returns traces and, if
    requested, one mid-recording frame with the ROIs drawn."""
    snap: dict = {}

    def on_frame(img, t, r, n=[0]):
        n[0] += 1
        # keep the last face frame up to frame 150 (tracking has settled), else the first one after
        if keep_overlay and r.face_found and (n[0] <= 150 or "img" not in snap):
            snap["img"] = draw_rois(img, r)
        if verbose and n[0] % 300 == 0:
            print(f"  {n[0]} frames ({t:.1f} s)", file=sys.stderr)

    with FaceRoiExtractor() as ex:
        tr = extract_traces(source, ex, max_frames=max_frames, on_frame=on_frame)
    return tr, snap.get("img")


def report(a: Analysis, traces: Traces) -> str:
    dur = traces.t[-1] - traces.t[0] if len(traces) > 1 else 0.0
    fps = (len(traces) - 1) / dur if dur > 0 else float("nan")
    lines = [
        f"frames: {len(traces)}  duration: {dur:.1f} s  measured fps: {fps:.2f}  "
        f"face found: {traces.face_found.mean():.0%}",
        f"method: {a.method}  overall HR: {a.overall.bpm:.1f} bpm  (SNR {a.overall.snr_db:.1f} dB)",
    ]
    if len(a.hr_bpm) > 1:
        lines.append(f"sliding HR: median {np.median(a.hr_bpm):.1f}, range {a.hr_bpm.min():.1f}"
                     f"-{a.hr_bpm.max():.1f} bpm over {len(a.hr_bpm)} windows")
    if dur < MIN_WINDOW_S:
        lines.append(f"warning: recording shorter than {MIN_WINDOW_S:g} s; estimate is unreliable")
    return "\n".join(lines)


def save_plots(out: Path, traces: Traces, a: Analysis, overlay: np.ndarray | None, title: str) -> list[Path]:
    from .plots import plot_pulse, plot_rgb_traces, plot_spectrum

    out.mkdir(parents=True, exist_ok=True)
    paths = [
        plot_rgb_traces(traces, out / "rgb_traces.png", title=title),
        plot_pulse(a, out / "pulse.png"),
        plot_spectrum(a, out / "spectrum.png"),
    ]
    if overlay is not None:
        p = out / "roi_overlay.png"
        cv2.imwrite(str(p), overlay)
        paths.append(p)
    return paths


def cmd_file(args) -> int:
    src = VideoFileSource(args.video)
    with src:
        traces, overlay = traces_from_source(src, args.max_frames, verbose=not args.quiet,
                                             keep_overlay=args.plots)
    if traces.face_found.sum() < 2:
        print("error: no face found in the video", file=sys.stderr)
        return 2
    a = analyze(traces.t, traces.rgb, method=args.method, fs=args.fs, window_s=args.window)
    print(report(a, traces))
    out = Path(args.out) if args.out else Path("out") / Path(args.video).stem
    if args.save_traces:
        out.mkdir(parents=True, exist_ok=True)
        traces.save(out / "traces.npz")
        np.savetxt(out / "hr.csv", np.column_stack([a.hr_t, a.hr_bpm, a.hr_snr_db]), delimiter=",",
                   header="t_center_s,bpm,snr_db", comments="", fmt="%.4f")
    if args.plots:
        for p in save_plots(out, traces, a, overlay, Path(args.video).name):
            print(f"saved {p}")
    return 0


def cmd_live(args) -> int:
    from .sources import WebcamSource
    from .viewer import run_live

    if args.video:  # stand-in for a camera: play a file through the live path in real time
        src: FrameSource = VideoFileSource(args.video)
        realtime = not args.no_realtime
    else:
        src = WebcamSource(args.device, width=args.width, height=args.height, fps=args.cam_fps)
        realtime = False
    print("press q or Esc in the window to stop", file=sys.stderr)
    last = {}

    def keep(img, state):
        last["img"], last["state"] = img, state

    with src:
        traces, proc = run_live(src, method=args.method, window_s=args.window, fs=args.fs,
                                show=not args.headless, realtime=realtime, max_seconds=args.max_seconds,
                                on_render=keep)
    if traces.face_found.sum() < 2:
        print("no face detected during the session", file=sys.stderr)
        return 2
    st = last.get("state")
    if st is not None and st.bpm is not None:
        print(f"last live HR: {st.bpm:.1f} bpm (SNR {st.snr_db:.1f} dB)")
    a = analyze(traces.t, traces.rgb, method=args.method, fs=args.fs, window_s=args.window)
    print(report(a, traces))
    if args.plots:
        out = Path(args.out) if args.out else Path("out") / "live"
        for p in save_plots(out, traces, a, None, "live session"):
            print(f"saved {p}")
        if "img" in last:
            cv2.imwrite(str(out / "last_frame.png"), last["img"])
            print(f"saved {out / 'last_frame.png'}")
    return 0


def _window(v: str) -> float:
    w = float(v)
    if not MIN_WINDOW_S <= w <= MAX_WINDOW_S:
        raise argparse.ArgumentTypeError(f"must be between {MIN_WINDOW_S:g} and {MAX_WINDOW_S:g} s")
    return w


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="rppg", description="Remote photoplethysmography heart-rate estimation.")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--method", choices=sorted(METHODS), default="pos", help="pulse extraction method (default: pos)")
    common.add_argument("--window", type=_window, default=DEFAULT_WINDOW_S, help="HR window in seconds, 10-20 (default: 15)")
    common.add_argument("--fs", type=float, default=DEFAULT_FS, help="uniform resampling rate in Hz (default: 30)")
    common.add_argument("--plots", action="store_true", help="save debug plots (RGB traces, filtered pulse, spectrum)")
    common.add_argument("--out", help="output folder for plots/traces (default: out/<video name>)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    f = sub.add_parser("file", parents=[common], help="analyze a video file")
    f.add_argument("video")
    f.add_argument("--max-frames", type=int, default=None)
    f.add_argument("--save-traces", action="store_true", help="also save traces.npz and hr.csv")
    f.add_argument("-q", "--quiet", action="store_true")
    f.set_defaults(func=cmd_file)

    lv = sub.add_parser("live", parents=[common], help="live webcam view with waveform and bpm")
    lv.add_argument("--device", default=0, type=lambda v: int(v) if v.isdigit() else v,
                    help="camera index or path, e.g. 0 or /dev/video2 (default: 0)")
    lv.add_argument("--width", type=int, default=640)
    lv.add_argument("--height", type=int, default=480)
    lv.add_argument("--cam-fps", type=float, default=30)
    lv.add_argument("--video", help="use a video file instead of a camera (played in real time)")
    lv.add_argument("--no-realtime", action="store_true", help="with --video: process as fast as possible")
    lv.add_argument("--headless", action="store_true", help="no window (for testing)")
    lv.add_argument("--max-seconds", type=float, default=None)
    lv.set_defaults(func=cmd_live)

    g = sub.add_parser("gui", help="desktop app: pick a camera or file, pulse overlay, waveform and bpm")
    g.add_argument("video", nargs="?", help="optionally preselect a video file")
    g.set_defaults(func=cmd_gui)
    return ap


def cmd_gui(args) -> int:
    from .gui import main as gui_main

    return gui_main(file=args.video)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)
