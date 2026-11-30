"""Entry point of the packaged app: no arguments opens the desktop app,
otherwise it behaves like the `rppg` command line (file / live / gui)."""

import multiprocessing
import sys

from rppg.cli import main

if __name__ == "__main__":
    multiprocessing.freeze_support()
    sys.exit(main(sys.argv[1:] or ["gui"]))
