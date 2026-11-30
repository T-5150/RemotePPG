"""Mean absolute error (bpm) against ground truth for a dataset folder.

    uv run python eval.py data/UBFC-rPPG/DATASET_2 [--methods green chrom pos] [--out out/eval]

Face/ROI traces are cached per video in <out>/cache/, so re-running with other
methods or windows skips the slow video pass. Results: per_subject.csv and
summary.json in --out.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from rppg.cli import traces_from_source
from rppg.evaluation import (
    evaluate_subject,
    find_subjects,
    format_summary,
    load_ground_truth,
    summarize,
    write_results,
)
from rppg.roi import Traces
from rppg.signal import METHODS
from rppg.sources import VideoFileSource


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", help="dataset root (searched recursively for subject folders)")
    ap.add_argument("--methods", nargs="+", choices=sorted(METHODS), default=sorted(METHODS))
    ap.add_argument("--window", type=float, default=15.0)
    ap.add_argument("--out", default="out/eval")
    ap.add_argument("--limit", type=int, default=None, help="only the first N subjects")
    ap.add_argument("--no-cache", action="store_true")
    a = ap.parse_args(argv)

    subjects = find_subjects(a.dataset)[: a.limit]
    if not subjects:
        print(f"no subjects found under {a.dataset} (expected <subject>/vid.avi + ground_truth.txt "
              f"or gtdump.xmp)", file=sys.stderr)
        return 2
    out = Path(a.out)
    cache = out / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    results = []
    for i, s in enumerate(subjects, 1):
        cp = cache / f"{s.video.parent.parent.name}_{s.name}.npz"
        if cp.is_file() and not a.no_cache:
            tr = Traces.load(cp)
        else:
            print(f"[{i}/{len(subjects)}] {s.name}: extracting face traces ...", file=sys.stderr)
            with VideoFileSource(s.video) as src:
                tr, _ = traces_from_source(src, verbose=False)
            tr.save(cp)
        gt = load_ground_truth(s.gt_path)
        for m in a.methods:
            r = evaluate_subject(tr, gt, m, s.name, window_s=a.window)
            results.append(r)
            print(f"[{i}/{len(subjects)}] {s.name:12s} {m:6s} est {r.est_bpm:6.1f}  gt {r.gt_bpm:6.1f}  "
                  f"err {r.abs_err:5.1f}  winMAE {r.window_mae:5.1f}  face {r.face_found:.0%}")
    summary = summarize(results)
    write_results(results, summary, out)
    print()
    print(format_summary(summary))
    print(f"\nresults in {out}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
