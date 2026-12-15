"""Verify the portable A6 observations with Python's standard library."""

from collections import Counter
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
from statistics import median

DATA = Path(__file__).resolve().parents[1] / "reports/evidence/a100/a6"
ARMS = ("eager", "encoder", "both", "decoder")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def verify(root=DATA):
    manifest = json.loads((root / "manifest.json").read_text())
    for name in ("summary.json", "trace.json", "environment.json", "requests.jsonl"):
        expected = (
            manifest["projection_sha256"]
            if name == "requests.jsonl"
            else manifest["archive_sha256"]["result/" + name]
        )
        require(sha256((root / name).read_bytes()).hexdigest() == expected, name)
    oracle = json.loads((root.parent / "oracle.json").read_text())
    rows = list(map(json.loads, (root / "requests.jsonl").read_text().splitlines()))
    keys = [(r["phase"], r["prompt"], r["rep"], r["arm"]) for r in rows]
    expected_keys = []
    for phase in ("smoke", "profile", "timing"):
        prompts = sorted(oracle) if phase == "timing" else ["prose-long-00"]
        for i, p in enumerate(prompts):
            for rep in range(2 if phase == "profile" else 5):
                start = (i + rep - 1) % 4 if rep else 0
                expected_keys.extend(
                    (phase, p, rep, a) for a in ARMS[start:] + ARMS[:start]
                )
    require(keys == expected_keys and len(keys) == 188, "unexpected A6 schedule")
    samples = dict(zip(keys, rows, strict=True))
    for index, (phase, p, rep, arm) in enumerate(keys):
        row = rows[index]
        ref = samples[phase, p, 0, "eager"]
        require(row["slot"] == index % 4, "arm order")
        require(row["raw_bytes"] == (128 if phase == "timing" else 16), "length")
        gold = oracle[p] if phase == "timing" else manifest["oracle_16_sha256"]
        require(row["ids_sha256"] == gold, "oracle divergence")
        for field in ("patches_sha256", "proposals_sha256"):
            require(row[field] == ref[field], field)
        stages = [stage for stage in ("encoder", "decoder") if arm in (stage, "both")]
        require(
            set(row["calls"]) == {s + "_replay" for s in stages}
            and all(c > 0 for c in row["calls"].values()),
            "unexpected replay coverage",
        )
        if rep:
            require(
                row["graph_count"] == samples[phase, p, 0, "decoder"]["graph_count"],
                "new capture",
            )

    summary = json.loads((root / "summary.json").read_text())
    timing = [r for r in rows if r["phase"] == "timing"]
    require(
        max(r["graph_bytes"] for r in timing) == summary["max_graph_bytes"] <= 2 << 30,
        "graph allocation",
    )
    setup = sum(
        samples["timing", p, 0, "decoder"]["graph_setup_s"] for p in sorted(oracle)
    )
    require(setup == summary["total_setup_s"], "setup duration")
    baseline = summary["arms"]["eager"]
    for arm in ARMS:
        measured = [r for r in timing if r["arm"] == arm and r["rep"]]
        metrics = summary["arms"][arm]
        visible = sorted(r["first_visible_s"] for r in measured)[
            ceil(0.95 * len(measured)) - 1
        ]
        require(visible == metrics["first_visible_p95_s"], "visible p95")
        require(
            max(r["peak_bytes"] for r in measured) == metrics["peak_bytes"],
            "peak memory",
        )
        require(
            sum((Counter(r["calls"]) for r in measured), Counter()) == metrics["calls"],
            "replay totals",
        )
        for band in ("short", "long"):
            total = sum(
                median(r["elapsed"] for r in measured if r["prompt"] == p)
                for p in sorted(oracle)
                if band in p
            )
            require(total == metrics["seconds"][band], band)
        if arm != "eager":
            long_ratio = metrics["seconds"]["long"] / baseline["seconds"]["long"]
            visible_ratio = visible / baseline["first_visible_p95_s"]
            require(
                1 - long_ratio == metrics["long_saving"]
                and visible_ratio - 1 == metrics["visible_change"],
                arm,
            )
            require(
                (long_ratio <= 0.9 and visible_ratio <= 1.05) == metrics["advance"],
                "gate",
            )
    trace = json.loads((root / "trace.json").read_text())
    for arm in ARMS:
        for stage in ("request", "draft", "decoder"):
            event = trace[f"blt/{arm}/{stage}"]
            require(
                event["wall_ns"] == event["gpu_active_ns"] + event["gpu_uncovered_ns"],
                stage,
            )


if __name__ == "__main__":
    verify()
    print("A6 passed offline verification across 188 requests and 12 Nsight ranges.")
