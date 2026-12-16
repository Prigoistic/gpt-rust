"""Register any command before launch, without writing command arguments or secrets."""

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "runs"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if (
        not args.experiment.replace("-", "").replace("_", "").isalnum()
        or not args.command
    ):
        parser.error("provide a short experiment name followed by the command")
    folder = ROOT / (
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ-") + args.experiment
    )
    folder.mkdir(parents=True)
    print(folder, flush=True)

    start = time.monotonic()

    def write(state):
        path = folder / "run.tmp"
        data = {"status": state}
        if state != "RUNNING":
            data["runtime_s"] = round(time.monotonic() - start, 3)
        path.write_text(json.dumps(data) + "\n")
        path.replace(folder / "run.json")

    write("RUNNING")
    try:
        result = subprocess.run(
            [arg.replace("{run}", str(folder)) for arg in args.command],
            env=dict(os.environ, BLT_RUN_DIR=str(folder)),
        )
    except KeyboardInterrupt:
        write("CANCELLED")
        return 130
    except OSError:
        write("FAILED")
        raise
    write("COMPLETED" if result.returncode == 0 else "FAILED")
    return result.returncode


if __name__ == "__main__":
    sys.exit(main())
