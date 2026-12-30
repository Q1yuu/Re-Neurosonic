"""Return 0 for matched PASS, 1 for matched FAIL and 2 for BLOCKED."""

import argparse
import json
from pathlib import Path

from Src.final import load_final
from Src.final_evaluation import acceptance


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("report", type=Path)
    args = p.parse_args()
    result = acceptance(json.loads(args.report.read_text()), load_final())
    print(json.dumps(result, indent=2, allow_nan=False))
    raise SystemExit({"PASS": 0, "FAIL": 1, "BLOCKED": 2}[result["status"]])


if __name__ == "__main__":
    main()
