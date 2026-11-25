"""Validate all paired observations before selecting a development-only policy."""

import argparse
import gzip
import json
import math
import random
import statistics
from collections import Counter, defaultdict
from pathlib import Path


def analyze(rows):
    expected_names = {
        f"{domain}-{band}-{index:02}"
        for domain in ("prose", "hindi", "python")
        for band in ("short", "long")
        for index in range(4)
    }
    references = [r for r in rows if r["phase"] == "native_oracle"]
    oracles = {r["prompt"]: r["ids"] for r in references}
    if set(oracles) != expected_names or len(references) != len(expected_names):
        raise ValueError("incomplete development oracle set")
    failed = [
        r
        for r in rows
        if "exact" in r
        and (not r["exact"] or r["ids"] != oracles[r["prompt"]][: r["cap"]])
    ]
    if failed:
        raise ValueError("output mismatch on " + failed[0]["prompt"])
    expected_warmups = {
        (name, cap, width, guard)
        for name in oracles
        for cap in (32, 128)
        for width, guard in ((1, "reuse"), (4, "reuse"), (8, "reuse"), (4, "original"))
    }
    warmups = [r for r in rows if r["phase"] == "parity_warmup"]
    if len(warmups) != len(expected_warmups) or expected_warmups != {
        (r["prompt"], r["cap"], r["width"], r["guard"]) for r in warmups
    }:
        raise ValueError("incomplete parity warmup matrix")
    (decision,) = [r for r in rows if r["phase"] == "guard_decision"]
    width_warmups = [r for r in rows if r["phase"] == "width" and r["rep"] == 0]
    wanted = {
        (name, cap, width)
        for name in oracles
        for cap in (32, 128)
        for width in (1, 4, 8)
    }
    actual = {(r["prompt"], r["cap"], r["width"]) for r in width_warmups}
    if (
        len(width_warmups) != len(wanted)
        or actual != wanted
        or any(r["guard"] != decision["choice"] for r in width_warmups)
    ):
        raise ValueError("incomplete width warmup matrix")
    result = {"guard": decision}
    totals = {}
    widths = {}
    for phase in ("guard", "width"):
        grouped = defaultdict(dict)
        for r in rows:
            if r["phase"] != phase or not r["rep"]:
                continue
            if phase == "width" and r["guard"] != decision["choice"]:
                raise ValueError("width sweep changed the selected guard")
            arm = r["guard"] if phase == "guard" else r["width"]
            key = (r["prompt"], r["cap"], r["rep"])
            if key in grouped[arm]:
                raise ValueError("duplicate request")
            grouped[arm][key] = r
        expected_arms = {"original", "reuse"} if phase == "guard" else {1, 4, 8}
        if set(grouped) != expected_arms:
            raise ValueError(f"incomplete {phase} arms")
        summaries = {}
        for arm, samples in grouped.items():
            expected = {
                (name, cap, rep)
                for name in oracles
                for cap in (32, 128)
                for rep in (1, 2, 3)
            }
            if set(samples) != expected:
                raise ValueError("incomplete pairs")
            cells = {}
            for name in oracles:
                for cap in (32, 128):
                    cells[name, cap] = statistics.median(
                        samples[name, cap, i]["elapsed"] for i in (1, 2, 3)
                    )
            visible = [
                r["first_visible_s"] + r["setup_s"]
                for r in samples.values()
                if r["first_visible_s"] is not None
            ]
            total = sum(cells.values())
            summaries[arm] = dict(
                time_s=total,
                p95_visible_s=sorted(visible)[math.ceil(0.95 * len(visible)) - 1],
                missing_visible=len(samples) - len(visible),
                reference_positions=sum(r.get("checked", 0) for r in samples.values()),
                changed_decisions=sum(r.get("changed", 0) for r in samples.values()),
                median_completion_s={
                    cap: statistics.median(v for (_, c), v in cells.items() if c == cap)
                    for cap in (32, 128)
                },
                fallbacks=sum(r["fallbacks"] for r in samples.values()),
                bytes_per_s=sum(r["raw_bytes"] for r in samples.values())
                / sum(r["elapsed"] for r in samples.values()),
                reuses=sum(r["reuses"] for r in samples.values()),
                proposed=sum(
                    t["proposed"] for r in samples.values() for t in r["rounds"]
                ),
                rejected=sum(
                    t["proposed"] - t["accepted"]
                    for r in samples.values()
                    for t in r["rounds"]
                ),
                peak_bytes=max(r["peak_bytes"] for r in samples.values()),
                by_domain_s={
                    d: sum(v for (n, _), v in cells.items() if n.startswith(d + "-"))
                    for d in ("prose", "hindi", "python")
                },
            )
            if phase == "width":
                totals[arm] = cells
        result[phase + "_arms"] = summaries
        if phase == "width":
            widths = summaries
    if set(widths) != {1, 4, 8}:
        raise ValueError("missing width")
    eligible = [
        w
        for w in (4, 8)
        if widths[w]["p95_visible_s"] <= 1.1 * widths[1]["p95_visible_s"]
        and widths[w]["missing_visible"] == widths[1]["missing_visible"]
        and widths[w]["time_s"] <= 0.9 * widths[1]["time_s"]
    ]
    choice = min(eligible, key=lambda w: widths[w]["time_s"]) if eligible else 1
    rng = random.Random(42)
    strata = defaultdict(list)
    for name in sorted(oracles):
        strata[name.rsplit("-", 1)[0]].append(name)
    draws = []
    width_comparison = []
    for _ in range(5000):
        docs = [
            n for names in strata.values() for n in rng.choices(names, k=len(names))
        ]

        def summed(w):
            return sum(totals[w][n, cap] for n in docs for cap in (32, 128))

        draws.append(1 - summed(choice) / summed(1))
        width_comparison.append(1 - summed(8) / summed(4))
    draws.sort()
    width_comparison.sort()
    result["eight_vs_four_savings_interval"] = [
        width_comparison[124],
        width_comparison[4874],
    ]
    result["candidate_width"] = choice
    result["development_savings_interval"] = [draws[124], draws[4874]]
    result["phase_counts"] = dict(Counter(r["phase"] for r in rows))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("records", type=Path)
    args = p.parse_args()
    reader = gzip.open if args.records.suffix == ".gz" else open
    with reader(args.records, "rt", encoding="utf-8") as stream:
        print(json.dumps(analyze(list(map(json.loads, stream))), indent=2))
