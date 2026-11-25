"""Validate the paired control and print median request times including cache setup."""
import json
import statistics
import sys
from pathlib import Path


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def main(directory):
    parity = read_rows(directory / "parity.jsonl")
    steps = [r for r in parity if "ref" in r]
    generations = [r for r in parity if r["event"] == "generate"]
    if (len(steps) != 72 or len(generations) != 9
            or not all(r["ref"] == r["actual"] and r["patches_equal"] for r in steps)
            or not all(r["exact"] for r in generations)):
        raise ValueError("incomplete or divergent parity observations")
    print(f"{len(steps)} transitions, max absolute logit difference {max(r['error'] for r in steps)}")
    for name in ("smoke.jsonl", "longer.jsonl"):
        print(name)
        summarize_timings(read_rows(directory / name))


def summarize_timings(records):
    rows = [r for r in records if "width" in r]
    if len(rows) != 48 or not all(r["exact"] for r in rows):
        raise ValueError("incomplete or divergent timings")
    for name in ("prose", "code", "hindi"):
        print(name)
        for mode, width in (("entropy_only", 1), ("global", 1), ("global", 4), ("global", 8)):
            observations = [r for r in rows if (r["prompt"], r["mode"], r["width"]) == (name, mode, width)]
            if sorted(r["rep"] for r in observations) != list(range(4)):
                raise ValueError(f"incomplete repetitions for {name}, {mode}, {width}")
            timed = [r for r in observations if r["rep"] > 0]
            elapsed = statistics.median(r["seconds"] + r["setup_s"] for r in timed)
            visible = statistics.median(r["first_visible_s"] + r["setup_s"] for r in timed)
            print(f"  {mode:12} {width}  {elapsed:.3f} s  {1000 * visible:.1f} ms visible")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent)
