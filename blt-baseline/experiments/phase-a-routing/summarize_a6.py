"""Verify all paired A6 requests before evaluating the development gate."""

from collections import Counter
import json
from math import ceil, isfinite
from pathlib import Path
from statistics import median
import sys

from a6 import ARMS, order, validate


def analyze(rows, oracle):
    prompts = [f"prose-{band}-{i:02}" for band in ("long", "short") for i in range(4)]
    expected = Counter((p, r, a) for p in prompts for r in range(5) for a in ARMS)
    if Counter((r["prompt"], r["rep"], r["arm"]) for r in rows) != expected:
        raise ValueError("incomplete or duplicate A6 timing matrix")
    by_key = {(r["prompt"], r["rep"], r["arm"]): r for r in rows}
    for row in rows:
        p, rep, arm = row["prompt"], row["rep"], row["arm"]
        if (
            row["profile"]
            or "error" in row
            or not 0 <= row["graph_bytes"] <= 2 << 30
            or not 0 <= row["graph_count"] <= 256
            or len(oracle[p]) != 128
            or row["raw_bytes"] != 128
            or order(rep, prompts.index(p)).index(arm) != row["slot"]
        ):
            raise ValueError("invalid A6 timing row")
        validate(row, by_key[p, 0, "eager"], oracle[p])
        for key in ("elapsed", "first_visible_s"):
            if not row[key] or not isfinite(row[key]) or row[key] < 0:
                raise ValueError("missing or invalid " + key)
        if rep and row["graph_count"] != by_key[p, 0, "decoder"]["graph_count"]:
            raise ValueError("unexpected capture during timing")

    results = {}
    for arm in ARMS:
        timed = [r for r in rows if r["rep"] and r["arm"] == arm]
        visible = sorted(r["first_visible_s"] for r in timed)
        times = {
            p: median(by_key[p, i, arm]["elapsed"] for i in range(1, 5))
            for p in prompts
        }
        totals = {
            band: sum(t for p, t in times.items() if band in p)
            for band in ("short", "long")
        }
        results[arm] = dict(
            seconds=totals,
            first_visible_p95_s=visible[ceil(0.95 * len(visible)) - 1],
            peak_bytes=max(r["peak_bytes"] for r in timed),
            calls=dict(sum((Counter(r["calls"]) for r in timed), Counter())),
        )
        if arm != "eager":
            baseline = results["eager"]
            saving = 1 - totals["long"] / baseline["seconds"]["long"]
            visible_change = (
                results[arm]["first_visible_p95_s"] / baseline["first_visible_p95_s"]
                - 1
            )
            results[arm].update(
                long_saving=saving,
                visible_change=visible_change,
                advance=totals["long"] <= 0.9 * baseline["seconds"]["long"]
                and results[arm]["first_visible_p95_s"]
                <= 1.05 * baseline["first_visible_p95_s"],
            )
    return dict(
        arms=results,
        max_graph_bytes=max(r["graph_bytes"] for r in rows),
        total_setup_s=sum(by_key[p, 0, "decoder"]["graph_setup_s"] for p in prompts),
    )


if __name__ == "__main__":
    rows, refs = (
        list(map(json.loads, Path(p).read_text().splitlines())) for p in sys.argv[1:]
    )
    print(json.dumps(analyze(rows, {r["prompt"]: r["ids"] for r in refs}), indent=2))
