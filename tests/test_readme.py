"""Keep the README honest: documented commands and options must exist, and the
results table must match the last evaluation run if one is present."""

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

from rppg.cli import build_parser

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text()


def _sub_help(name):
    ap = build_parser()
    sub = next(a for a in ap._actions if a.__class__.__name__ == "_SubParsersAction")
    return sub.choices[name].format_help()


def test_readme_has_medical_disclaimer():
    assert "not a medical device" in README.lower()


@pytest.mark.parametrize("cmd", ["file", "live"])
def test_documented_cli_options_exist(cmd):
    helptext = _sub_help(cmd)
    lines = [ln for ln in README.splitlines() if f"rppg {cmd}" in ln]
    if cmd == "file":  # options table documents the file command
        lines += [ln for ln in README.splitlines() if ln.startswith("| `--")]
    opts = {o for ln in lines for o in re.findall(r"(--[a-z][a-z-]+)", ln)}
    assert opts, f"no options documented for {cmd}"
    for o in opts:
        assert o in helptext, f"README documents {o} for '{cmd}' but the CLI lacks it"


def test_documented_eval_options_exist():
    helptext = subprocess.run([sys.executable, str(ROOT / "eval.py"), "--help"], capture_output=True, text=True).stdout
    for ln in README.splitlines():
        if "eval.py" in ln and "--" in ln:
            for o in re.findall(r"(--[a-z][a-z-]+)", ln):
                assert o in helptext, o


def test_documented_lock_options_exist():
    script = (ROOT / "scripts" / "lock_camera.sh").read_text()
    for ln in README.splitlines():
        if "lock_camera.sh" in ln:
            for o in re.findall(r"(--[a-z][a-z-]+)", ln):
                assert f"{o})" in script or f"|{o})" in script, o


def test_readme_images_exist():
    for img in re.findall(r"!\[[^\]]*\]\(([^)]+)\)", README):
        if not img.startswith("http"):
            assert (ROOT / img).is_file(), img


def test_layout_section_lists_real_files():
    for rel in ["src/rppg/gui.py", "src/rppg/magnify.py", "src/rppg/sources.py", "src/rppg/roi.py", "src/rppg/signal.py", "src/rppg/hr.py",
                "src/rppg/pipeline.py", "src/rppg/viewer.py", "src/rppg/cli.py", "eval.py",
                "scripts/lock_camera.sh", "scripts/debug_roi.py"]:
        assert (ROOT / rel).is_file(), rel
        assert Path(rel).name in README, rel


SUMMARY = ROOT / "out" / "eval" / "summary.json"


@pytest.mark.skipif(not SUMMARY.is_file(), reason="no local evaluation results")
def test_results_table_matches_evaluation():
    s = json.loads(SUMMARY.read_text())
    if s.get("pos", {}).get("n_subjects") != 10:
        pytest.skip("local evaluation is not the 10-subject run documented in the README")
    rows = {m: ln for m in ("pos", "chrom", "green") for ln in README.splitlines()
            if ln.lower().startswith(f"| {m}") or ln.lower().startswith(f"| **{m}")}
    for m, ln in rows.items():
        nums = [float(x) for x in re.findall(r"\d+\.\d+", ln)]
        assert nums[0] == pytest.approx(s[m]["mae_bpm"], abs=0.005), m
        assert nums[1] == pytest.approx(s[m]["rmse_bpm"], abs=0.005), m
        assert nums[-1] == pytest.approx(s[m]["window_mae_bpm"], abs=0.005), m
