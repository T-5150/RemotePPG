import os
import stat
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from rppg.roi import RoiResult
from rppg.viewer import PANEL_H, LiveProcessor, LiveState, render
from synth import skin_traces

ROOT = Path(__file__).resolve().parents[1]
LOCK = ROOT / "scripts" / "lock_camera.sh"


# ------------------------------------------------------------ live processing

def test_live_processor_warms_up_then_tracks_72bpm():
    t, rgb = skin_traces(bpm=72, duration=30, fps=30, seed=0)
    proc = LiveProcessor("pos", window_s=15)
    seen = []
    for ti, c in zip(t, rgb):
        s = proc.push(ti, c, True)
        if ti < 9.5:
            assert s.bpm is None  # still warming up (< 10 s)
        seen.append(s.bpm)
    assert proc.state.buffered_s <= 15.0 + 1e-9  # rolling buffer holds one window
    late = [b for ti, b in zip(t, seen) if ti > 12 and b is not None]
    assert late and np.all(np.abs(np.array(late) - 72) < 2)
    assert proc.state.wave is not None and len(proc.state.wave) == int(8 * 30)


def test_live_matches_offline_pipeline():
    """Same samples -> same bpm as the offline path (identical processing)."""
    from rppg.pipeline import analyze
    t, rgb = skin_traces(bpm=80, duration=15, fps=30, seed=1)
    proc = LiveProcessor("chrom", window_s=15, update_every_s=1e9)
    for ti, c in zip(t, rgb):
        proc.push(ti, c, True)
    proc._update()
    off = analyze(t, rgb, "chrom", window_s=15)
    assert proc.state.bpm == pytest.approx(off.hr_bpm[-1], abs=1e-9)


def test_live_no_face_gives_no_bpm():
    proc = LiveProcessor()
    for i in range(400):
        proc.push(i / 30, np.full(3, np.nan), False)
    assert proc.state.bpm is None


def test_render_layout():
    frame = np.zeros((480, 640, 3), np.uint8)
    poly = {"forehead": np.array([[100, 100], [200, 100], [200, 130], [100, 130]], np.int32)}
    st = LiveState(bpm=72.3, snr_db=5.0, buffered_s=15, wave=np.sin(np.linspace(0, 20, 240)), fps=30, face=True)
    out = render(frame, RoiResult(True, poly), st, "pos")
    assert out.shape == (480 + PANEL_H, 640, 3)
    assert out[100, 100:200].any()  # ROI box drawn
    assert out[480:].any()  # panel drawn
    # also renders without face / bpm
    out2 = render(frame, RoiResult(False), LiveState(), "pos")
    assert out2.shape == out.shape


SAMPLE = ROOT / "data" / "samples" / "portrait.jpg"


@pytest.mark.skipif(not SAMPLE.is_file(), reason="sample face image not downloaded")
def test_cli_live_with_fake_camera(tmp_path):
    """`live` end to end with WebcamSource fed by a fake capture (no hardware)."""
    code = f"""
import cv2, numpy as np, itertools, time
from rppg import cli
from rppg.sources import WebcamSource
img = cv2.imread({str(SAMPLE)!r}); img = cv2.resize(img, (410, 512))
class Cap:
    def __init__(self): self.i = 0
    def isOpened(self): return True
    def set(self, *a): return True
    def get(self, p): return 30.0
    def read(self):
        self.i += 1
        return (self.i <= 60), img.copy()
    def release(self): pass
clock = itertools.count(0, 1/30).__next__
orig = WebcamSource.__init__
def init(self, *a, **k):
    k.update(capture_factory=Cap, clock=clock); orig(self, *a, **k)
WebcamSource.__init__ = init
raise SystemExit(cli.main(["live", "--headless", "--plots", "--out", {str(tmp_path)!r}]))
"""
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-800:]
    assert "frames: 60" in r.stdout
    assert (tmp_path / "last_frame.png").is_file() and (tmp_path / "pulse.png").is_file()


# ----------------------------------------------------------- lock_camera.sh

NEW_UVC = """User Controls

                     brightness 0x00980900 (int)    : min=0 max=255 step=1 default=128 value=128
                           gain 0x00980913 (int)    : min=0 max=255 step=1 default=0 value=37
           power_line_frequency 0x00980918 (menu)   : min=0 max=2 default=2 value=2 (60 Hz)
      white_balance_temperature 0x0098091a (int)    : min=2000 max=6500 step=1 default=4000 value=4600 flags=inactive
        white_balance_automatic 0x0098090c (bool)   : default=1 value=1
         backlight_compensation 0x0098091c (int)    : min=0 max=1 step=1 default=0 value=0

Camera Controls

                  auto_exposure 0x009a0901 (menu)   : min=0 max=3 default=3 value=3 (Aperture Priority Mode)
         exposure_time_absolute 0x009a0902 (int)    : min=3 max=2047 step=1 default=250 value=166 flags=inactive
     exposure_dynamic_framerate 0x009a0903 (bool)   : default=0 value=1
"""

OLD_MINIMAL = """                     brightness 0x00980900 (int)    : min=0 max=255 step=1 default=128 value=128
                  exposure_auto 0x009a0901 (menu)   : min=0 max=3 default=3 value=3
              exposure_absolute 0x009a0902 (int)    : min=1 max=5000 step=1 default=156 value=300
"""


def _stub(tmp_path, ctrls):
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    (tmp_path / "ctrls.txt").write_text(ctrls)
    log = tmp_path / "log.txt"
    stub = bin_ / "v4l2-ctl"
    stub.write_text(f"""#!/usr/bin/env bash
for a in "$@"; do
  case "$a" in
    --list-ctrls) cat {tmp_path / 'ctrls.txt'}; exit 0 ;;
    --get-ctrl=*) n=${{a#--get-ctrl=}}; v=$(grep -E "^ *$n " {tmp_path / 'ctrls.txt'} | sed -E 's/.*value=([0-9]+).*/\\1/'); echo "$n: $v"; exit 0 ;;
    --set-ctrl=*) echo "${{a#--set-ctrl=}}" >> {log}; exit 0 ;;
  esac
done
""")
    stub.chmod(stub.stat().st_mode | stat.S_IEXEC)
    env = dict(os.environ, PATH=f"{bin_}:{os.environ['PATH']}", LOCK_CAMERA_SKIP_DEVCHECK="1")
    return env, log


def _sets(log):
    return dict(line.split("=", 1) for line in log.read_text().split()) if log.exists() else {}


linux_only = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="v4l2 / bash script is Linux-only")


@linux_only
def test_lock_camera_new_uvc_names(tmp_path):
    env, log = _stub(tmp_path, NEW_UVC)
    r = subprocess.run(["bash", str(LOCK)], env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    s = _sets(log)
    assert s["auto_exposure"] == "1"  # manual
    assert s["exposure_time_absolute"] == "166"  # frozen at current value
    assert s["exposure_dynamic_framerate"] == "0"
    assert s["white_balance_automatic"] == "0"
    assert s["white_balance_temperature"] == "4600"
    assert s["gain"] == "37"
    assert s["power_line_frequency"] == "1"  # 50 Hz default
    assert "focus_automatic_continuous" not in s  # not supported -> not touched


@linux_only
def test_lock_camera_old_names_explicit_values_and_warning(tmp_path):
    env, log = _stub(tmp_path, OLD_MINIMAL)
    r = subprocess.run(["bash", str(LOCK), "--exposure", "200", "--plf", "60"], env=env,
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    s = _sets(log)
    assert s == {"exposure_auto": "1", "exposure_absolute": "200"}
    assert "white balance lock" in r.stderr  # camera cannot lock WB -> warned


@linux_only
def test_lock_camera_dry_run_and_reset(tmp_path):
    env, log = _stub(tmp_path, NEW_UVC)
    r = subprocess.run(["bash", str(LOCK), "--dry-run"], env=env, capture_output=True, text=True)
    assert r.returncode == 0 and "auto_exposure=1" in r.stdout and not log.exists()
    r = subprocess.run(["bash", str(LOCK), "--reset"], env=env, capture_output=True, text=True)
    assert r.returncode == 0
    assert _sets(log) == {"auto_exposure": "3", "exposure_dynamic_framerate": "1", "white_balance_automatic": "1"}


@linux_only
def test_lock_camera_no_device(tmp_path):
    env, _ = _stub(tmp_path, NEW_UVC)  # stub v4l2-ctl, so this does not depend on v4l-utils being installed
    env.pop("LOCK_CAMERA_SKIP_DEVCHECK")
    r = subprocess.run(["bash", str(LOCK), "-d", str(tmp_path / "video9")], env=env, capture_output=True, text=True)
    assert r.returncode == 1 and "no camera" in r.stderr
