"""Run with python -m Scripts.pilot_v7 --name RUN. Add --execute to train."""

import sys

from Scripts.run_v7 import main


if __name__ == "__main__":
    main(["train", *sys.argv[1:]], stage="pilot")
