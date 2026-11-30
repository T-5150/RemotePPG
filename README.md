# rPPG: heart rate from a face video

Estimate heart rate without contact, from the tiny colour changes that each
heartbeat causes in facial skin (remote photoplethysmography, rPPG). Works
offline on video files and live from a webcam.

> **Not a medical device.** This is a research and learning project. Do not use
> it to diagnose, monitor or make decisions about anyone's health.

## How it works

```
video / webcam ─(frame, timestamp)─> face landmarks ─> forehead + cheek skin ROIs ─> mean RGB per frame
   ─> resample to a uniform 30 Hz ─> pulse extraction (green / CHROM / POS) ─> bandpass 0.7–4 Hz
   ─> Welch spectrum over a sliding 10–20 s window ─> heart rate (bpm)
```

- **Face and skin regions.** MediaPipe Face Mesh (478 landmarks, via the
  `FaceLandmarker` task) tracks the face. Three skin regions are taken from
  landmark polygons: the forehead and both cheeks, avoiding eyes, brows, hair
  and mouth.
- **Real timestamps.** Webcam frame rates are not constant, so every frame
  keeps its real capture time (monotonic clock for cameras, container
  timestamps for files). The colour traces are then resampled to a uniform
  rate before any filtering.
- **Pulse extraction.** Three methods:
  - `green`: the green channel alone. Simple, but sensitive to lighting and motion.
  - `chrom`: CHROM, de Haan & Jeanne, *IEEE TBME* 2013.
  - `pos` (default): Plane-Orthogonal-to-Skin, Wang et al., *IEEE TBME* 2017.
- **Heart rate.** The strongest peak of the Welch power spectrum within
  0.7–4 Hz (42–240 bpm), refined between frequency bins. An SNR value
  indicates how clear the peak is.
- **One pipeline.** File and webcam input go through exactly the same
  processing code. Only the frame source differs.

## Download

Ready-to-run builds are on the [Releases page](https://github.com/T-5150/RemotePPG/releases):

- **Linux:** `rPPG-<version>-x86_64.AppImage`. Make it executable and run it:
  `chmod +x rPPG-*.AppImage && ./rPPG-*.AppImage`.
  It needs the system's OpenGL ES / EGL libraries, which every normal
  desktop has (Mesa or the GPU driver). On a minimal install, add them, e.g.
  `sudo apt install libegl1 libgles2` on Debian/Ubuntu.
- **Windows:** `rPPG-<version>-windows-x64.zip`. Unzip it and run `rppg\rppg.exe`
  for the desktop app, or `rppg\rppg-cli.exe file video.mp4` in a terminal.
  The app is not code-signed, so on first launch Windows SmartScreen may warn:
  choose *More info → Run anyway*.

Run without arguments, the Linux AppImage opens the desktop app. With
arguments it works like the command line below (`file …`, `live …`).

## Install from source

Requires Linux (developed on Arch), Python 3.11 and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/T-5150/RemotePPG.git
cd RemotePPG
uv sync
uv run pytest -q   # optional: run the test suite
```

On first run, the MediaPipe face model (`face_landmarker.task`, ~3.7 MB) is
downloaded from Google's model storage into `models/`.

For the camera lock script you also need `v4l2-ctl` (Arch: `sudo pacman -S v4l-utils`).

Version pins:
- **OpenCV** is pinned to `>=4.11,<4.13`. Versions 4.13 and 4.14 crash when
  decoding the uncompressed AVI files of the UBFC-rPPG dataset.
- **PySide6** is pinned below 6.12. PySide6 6.12.0 corrupts the reference
  count of `None` on some Qt calls, which aborts Python 3.11.

## Usage

### Desktop app

```bash
uv run rppg gui                      # or: uv run python -m rppg gui
uv run rppg gui path/to/video.mp4    # preselect a file
```

Pick a camera or a video file in the sidebar and press **Start**. The app shows
the video with the skin regions, a live pulse waveform, the heart rate and a
signal-quality hint. You can change the method and the window length while
it runs.

**Show pulse on the face** makes the heartbeat visible. Each heartbeat changes
skin colour by well under 1%, invisible to the eye. The overlay amplifies that
real per-pixel change about 100× (adjustable), so the face visibly flushes and
pales with each beat. It works on a face-aligned grid using skin pixels only,
and it suppresses cells whose changes look like motion or edge effects rather
than pulse. It is a visualisation only and is not used for the heart-rate
estimate. The method is inspired by Eulerian Video Magnification (Wu et al.,
SIGGRAPH 2012).

The signal-quality label is a rough guide based on the spectral SNR:
- **good:** 5 dB or more
- **fair:** 0–5 dB
- **weak:** below 0 dB

These thresholds are not calibrated against accuracy.

### Video file

```bash
uv run python -m rppg file path/to/video.mp4
uv run python -m rppg file path/to/video.mp4 --method chrom --window 20 --plots
```

Example output:

```
frames: 1188  duration: 40.0 s  measured fps: 29.69  face found: 100%
method: pos  overall HR: 83.8 bpm  (SNR 9.9 dB)
sliding HR: median 83.9, range 82.4-87.2 bpm over 26 windows
```

| Option | Meaning |
|---|---|
| `--method {green,chrom,pos}` | pulse extraction method (default `pos`) |
| `--window S` | heart-rate window in seconds, 10–20 (default 15) |
| `--plots` | save debug plots: RGB traces, filtered pulse with sliding HR, spectrum, ROI overlay |
| `--out DIR` | where plots go (default `out/<video name>/`) |
| `--save-traces` | also save the raw traces (`traces.npz`) and per-window HR (`hr.csv`) |
| `--max-frames N` | only process the first N frames |

Recordings need at least 10 s of face video. 30 s or more gives steadier results.

### Live webcam

```bash
scripts/lock_camera.sh            # recommended: freeze exposure / white balance first
uv run python -m rppg live
uv run python -m rppg live --device /dev/video2 --method chrom --plots
```

The window shows the video with the skin regions, a rolling pulse waveform,
the current bpm and SNR. A reading appears after about 10 s of buffered
signal. Press `q` or `Esc` to quit. With `--plots`, the whole session is
analysed at the end and the plots are saved to `out/live/`.

`--video FILE` plays a recording through the live path in real time, which is
useful without a camera.

If the window does not open on Wayland, try `QT_QPA_PLATFORM=xcb uv run python -m rppg live`.

### Locking the camera

Auto exposure, auto white balance and auto gain constantly change the image
brightness and colour. Those changes are much larger than the pulse signal.
`scripts/lock_camera.sh` switches them off with `v4l2-ctl`. It only touches
controls your camera actually reports.

```bash
scripts/lock_camera.sh --list                 # what does my camera support?
scripts/lock_camera.sh                        # freeze the current auto values
scripts/lock_camera.sh --exposure 200 --wb 4500 --plf 60 -d /dev/video0
scripts/lock_camera.sh --dry-run              # show what would be set
scripts/lock_camera.sh --reset                # back to automatic
```

Let the camera adjust to your lighting first, then lock it. `--plf` sets the
mains anti-flicker filter (50 Hz default, use 60 in the Americas).

## Evaluation

`eval.py` computes the error against contact-sensor ground truth for a dataset folder.

```bash
uv run python eval.py data/UBFC-rPPG/DATASET_2 --out out/eval
uv run python eval.py data/UBFC-rPPG/DATASET_2 --methods pos --window 10
```

It supports both UBFC-rPPG layouts:
- **DATASET_2:** `subjectN/vid.avi` + `ground_truth.txt`.
- **DATASET_1:** `vid.avi` + `gtdump.xmp`.

The true heart rate is computed from the pulse oximeter's PPG waveform, using
the same spectral estimator and windows as the camera signal. The heart-rate
values the oximeter displays are not used: they contain dropouts (readings of
1 bpm). Face traces are cached in `out/eval/cache/`, so comparing methods again
is fast. Results are written to `per_subject.csv` and `summary.json`.

### Results on UBFC-rPPG

10 subjects of UBFC-rPPG DATASET_2 (1, 3, 4, 9, 10, 15, 18, 24, 39, 47), 15 s windows:

| Method | MAE per video (bpm) | RMSE (bpm) | Pearson r | within 5 bpm | MAE per 15 s window (bpm) |
|---|---|---|---|---|---|
| **POS** | **0.91** | 1.44 | 0.995 | 10/10 | **2.07** |
| CHROM | 1.13 | 1.58 | 0.995 | 10/10 | 2.27 |
| green | 12.47 | 25.92 | 0.145 | 8/10 | 10.77 |

How to read these:
- **Small sample.** This covers 10 of the 42 published subjects, all recorded
  with the same camera (Logitech C920), the same lighting setup and
  uncompressed video. Don't compare these numbers directly with papers that
  use the full dataset.
- **Per-window error is the realistic number.** Per-video error uses one
  estimate per recording, which is lenient. HR changes during these
  recordings (from 87 to 130 bpm in one subject).
- **Green fails here.** On two subjects it locks onto lighting or motion
  changes instead of the pulse. CHROM and POS cancel most of that by design.

The dataset is not included. Get it from the authors' page:
https://sites.google.com/view/ybenezeth/ubfcrppg. Put the subject folders in
`data/UBFC-rPPG/DATASET_2/`. If you use it, cite:
S. Bobbia, R. Macwan, Y. Benezeth, A. Mansouri, J. Dubois, "Unsupervised skin
tissue segmentation for remote photoplethysmography", *Pattern Recognition
Letters*, 2017.

## Known limitations

- **Motion.** Head movement, talking and facial expressions change the skin
  regions and the lighting on them. Accuracy drops quickly when the subject
  does not sit still.
- **Lighting.**
  - The method needs steady, reasonably bright, diffuse light.
  - Flickering lights (LED dimmers, some fluorescent tubes) and screen glow
    changing on the face add noise.
  - Very dark scenes leave too little signal.
- **Camera auto controls.** With auto exposure or auto white balance on,
  readings are unreliable. Use `scripts/lock_camera.sh`.
- **Untested conditions.** It has only been evaluated on a small, uniform
  dataset. Darker skin tones (weaker signal), beards, fringes or glasses over
  the regions, low resolution, and compressed video (phone recordings,
  streaming) are all expected to hurt accuracy and have not been measured.
- **Live mode with a real camera is not validated yet.** It has been tested by
  playing dataset videos through the live path, but not against a reference
  device on a live webcam.
- **Warm-up and latency.** The first reading needs 10 s of signal. Each
  reading reflects the last 10–20 s, so sudden HR changes show up with a delay.
- **Range.** 42–240 bpm. One face at a time (the first one detected).
- **Speed.** Processing runs at about 1.3–1.5× real time on a 4-core laptop
  CPU. Slower machines will drop frames. Results stay correct because real
  timestamps are used, but they will be noisier.
- **No medical validity.** No clinical testing, no certification, no
  arrhythmia handling. Again: **not a medical device.**

## Project layout

```
src/rppg/
  sources.py     FrameSource, WebcamSource, VideoFileSource -> (frame, timestamp)
  roi.py         face landmarks -> skin ROIs -> mean RGB traces
  signal.py      resampling, bandpass, green / CHROM / POS
  hr.py          Welch spectral peak, sliding window
  pipeline.py    analyze(): the single processing path used by file and live mode
  viewer.py      live OpenCV window: video, ROI boxes, waveform, bpm
  gui.py         desktop app (PySide6): source picker, pulse overlay, waveform, bpm
  magnify.py     real-time amplification of the pulse colour change on the face
  plots.py       debug plots
  evaluation.py  dataset loaders and metrics
  cli.py         python -m rppg file / live
eval.py          dataset evaluation (MAE etc.)
packaging/       PyInstaller spec, app entry point, icon, smoke test for builds
.github/workflows/release.yml  builds Linux + Windows on a version tag, drafts a release
scripts/
  build_appimage.sh  local Linux AppImage build
  lock_camera.sh lock exposure / white balance with v4l2-ctl
  debug_roi.py   ROI and RGB-trace debugging on a video or webcam
tests/           pytest suite (synthetic signals, fake camera, stub v4l2-ctl)
```

## References

- G. de Haan, V. Jeanne, "Robust pulse rate from chrominance-based rPPG", *IEEE Trans. Biomed. Eng.* 60(10), 2013.
- W. Wang, A. C. den Brinker, S. Stuijk, G. de Haan, "Algorithmic principles of remote PPG", *IEEE Trans. Biomed. Eng.* 64(7), 2017.
- S. Bobbia et al., "Unsupervised skin tissue segmentation for remote photoplethysmography", *Pattern Recognition Letters*, 2017 (UBFC-rPPG).
- H.-Y. Wu, M. Rubinstein, E. Shih, J. Guttag, F. Durand, W. T. Freeman, "Eulerian Video Magnification for Revealing Subtle Changes in the World", *ACM Trans. Graph.* (SIGGRAPH) 31(4), 2012.
- MediaPipe Face Landmarker: https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker
