# PyInstaller spec for the rPPG desktop app (one-folder build).
# Build with: scripts/build_appimage.sh  (or: pyinstaller packaging/rppg.spec)
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs

ROOT = Path(SPECPATH).parent
MODEL = ROOT / "models" / "face_landmarker.task"
if not MODEL.is_file():
    raise SystemExit(f"missing {MODEL}: run `uv run python -c 'from rppg.roi import ensure_model; ensure_model()'`")

datas = [(str(MODEL), "models")]
datas += collect_data_files("mediapipe", excludes=["**/*.pyc", "**/testdata/**"])
binaries = collect_dynamic_libs("mediapipe")

a = Analysis(
    [str(ROOT / "packaging" / "rppg_app.py")],
    pathex=[str(ROOT / "src")],
    binaries=binaries,
    datas=datas,
    hiddenimports=["rppg.gui", "rppg.magnify", "rppg.viewer", "rppg.plots"],
    excludes=["tkinter", "matplotlib.backends.backend_tkagg", "matplotlib.backends.backend_qtagg",
              "matplotlib.backends.backend_qt5agg", "IPython", "pytest", "sounddevice"],
    noarchive=False,
)


def _keep(entry):
    # OpenCV's own Qt platform plugins and fonts are only for cv2.imshow; the app
    # draws with PySide6, and mixing two Qt plugin sets can break startup.
    dest = entry[0].replace("\\", "/")
    return not (dest.startswith("cv2/qt/") or "/cv2/qt/" in dest)


a.binaries = [b for b in a.binaries if _keep(b)]
a.datas = [d for d in a.datas if _keep(d)]

pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="rppg",
    console=True,
    strip=False,
    upx=False,
)
coll = COLLECT(exe, a.binaries, a.datas, strip=False, upx=False, name="rppg")
