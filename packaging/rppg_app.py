"""Entry point of the packaged app: no arguments opens the desktop app,
otherwise it behaves like the `rppg` command line (file / live / gui)."""

import multiprocessing
import os
import sys

from rppg.cli import main

if __name__ == "__main__":
    multiprocessing.freeze_support()
    # The windowed Windows build has no console: give print() somewhere to go.
    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w")
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w")
    sys.exit(main(sys.argv[1:] or ["gui"]))
