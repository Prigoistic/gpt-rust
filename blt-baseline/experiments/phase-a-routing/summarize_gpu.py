"""Verify the complete native pilot and report paired timing by input band."""

import argparse
import json
from pathlib import Path
from statistics import median


def analyze(rows, refs):
    samples = {}
    names = {f"prose-{band}-{i:02}" for band in ("short", "long") for i in range(4)}
    modes = ("rolling", "fixed", "cached")
    for r in rows:
        n = r["prompt"]
        key = n, r["mode"], r["rep"]
        if (
            key in samples
            or n not in names
            or not r["exact"]
            or r["ids"] != refs[n]
            or len(r["ids"]) != 128
        ):
            raise ValueError("unexpected, duplicate, or divergent native result")
        samples[key] = r
    if set(samples) != {(n, m, i) for n in names for m in modes for i in range(4)}:
        raise ValueError("incomplete pilot")
    summary = {}
    for band in ("short", "long"):
        group = sorted(n for n in names if n.split("-")[1] == band)
        times = {
            m: sum(
                median(samples[n, m, i]["elapsed"] for i in (1, 2, 3)) for n in group
            )
            for m in modes
        }
        summary[band] = dict(
            seconds=times,
            cache_vs_fixed_saving=1 - times["cached"] / times["fixed"],
            cache_vs_rolling_saving=1 - times["cached"] / times["rolling"],
            peak_allocated_bytes={
                m: max(samples[n, m, i]["peak_bytes"] for n in group for i in (1, 2, 3))
                for m in modes
            },
        )
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("requests", "oracles"):
        p.add_argument(n, type=Path)
    a = p.parse_args()
    with a.requests.open() as r, a.oracles.open() as g:
        refs = {
            x["prompt"]: x["ids"]
            for x in map(json.loads, g)
            if x["phase"] == "native_oracle"
        }
        print(json.dumps(analyze(map(json.loads, r), refs), indent=2))
