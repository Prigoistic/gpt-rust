"""Recompute Phase A results from the portable A100 projections, without CUDA."""

import json
from collections import Counter
from math import ceil
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1] / "reports/evidence/a100"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(name):
    return json.loads((ROOT / f"{name}.json").read_text())


def rows(name):
    return list(map(json.loads, (ROOT / f"{name}.jsonl").read_text().splitlines()))


def matrix(name, prompts, modes):
    samples = rows(name)
    expected = Counter((p, m, i) for p in prompts for m in modes for i in range(4))
    actual = Counter((r["prompt"], r["mode"], r["rep"]) for r in samples)
    require(actual == expected, f"{name} missing, duplicate or unexpected row")
    require(all(r["exact"] and r["raw_bytes"] == 128 for r in samples), name)
    return {(r["prompt"], r["mode"], r["rep"]): r for r in samples}


def cache():
    oracle = read("oracle")
    modes = ("rolling", "fixed", "cached")
    require(len(oracle) == 8, "cache oracle size")
    samples = matrix("cache", oracle, modes)
    for (prompt, mode, rep), row in samples.items():
        require(row["ids_sha256"] == oracle[prompt], (prompt, mode, rep))
    for band in ("short", "long"):
        names = [f"prose-{band}-{i:02}" for i in range(4)]
        times = {
            mode: sum(median(samples[p, mode, i]["elapsed"] for i in (1, 2, 3))
                      for p in names)
            for mode in modes
        }
        print(band, times)
        if band == "long":
            savings = [1 - times["cached"] / times[m] for m in ("fixed", "rolling")]
            require(min(savings) < 0.10, "cache decision changed")
            print("Cache savings vs fixed and rolling", savings)


def precision():
    pilot = rows("precision")
    refs = {r["prompt"]: r["ids_sha256"] for r in pilot if r["phase"] == "baseline"}
    arms = [("baseline", "fp32"), ("live", "tf32"), ("live", "fp16"),
            ("boundaries", "tf32"), ("boundaries", "fp16")]
    keys = Counter((r["prompt"], r["phase"], r["mode"]) for r in pilot)
    require(len(refs) == 24 and keys == Counter((p, a, m) for p in refs for a, m in arms),
            "incomplete precision pilot")
    for row in pilot:
        if row["phase"] == "live":
            require(row["exact"] and row["ids_sha256"] == refs[row["prompt"]], row["prompt"])
    for mode, failures in (("tf32", {}), ("fp16", {"prose-long-00": 18})):
        calls = [r for r in pilot if r["phase"] == "boundaries" and r["mode"] == mode]
        require(sum(r["total"] for r in calls) == 479, mode)
        require({r["prompt"]: r["mismatches"] for r in calls if r["mismatches"]} == failures, mode)
    diag = read("diagnosis")
    for arm in diag["variants"].values():
        require(arm["added"] == [96] and not arm["removed"], "boundary mismatch")
        require(diag["fp32_scores_at_94_to_97"][1] < diag["cutoff"] < arm["scores_at_94_to_97"][1],
                "threshold crossing")

    samples = matrix("latency", refs, ("fp32", "tf32"))
    savings = []
    for p in refs:
        for i in range(4):
            a, b = samples[p, "fp32", i], samples[p, "tf32", i]
            require(a["ids_sha256"] == b["ids_sha256"], (p, i))
            if i:
                savings.append(1 - b["seconds"] / a["seconds"])
    for mode in ("fp32", "tf32"):
        timed = [r for (_, m, i), r in samples.items() if m == mode and i]
        visible = sorted(r["first_visible_s"] for r in timed)
        print(mode, "median seconds", median(r["seconds"] for r in timed),
              "p95 visible seconds", visible[ceil(.95 * len(visible)) - 1])
    print("Median paired saving", median(savings))


def profiles():
    stages = read("attribution")
    total = sum(r["kernel_ns"] for r in stages.values())
    print("Entropy kernel share", stages["blt/entropy_forward"]["kernel_ns"] / total)
    trace = read("trace")
    for name, r in trace.items():
        require(r["gpu_active_ns"] + r["gpu_uncovered_ns"] == r["wall_ns"], name)
    print("Decoder share of draft gaps",
          trace["blt/draft_decoder"]["gpu_uncovered_ns"] / trace["blt/draft"]["gpu_uncovered_ns"])
    graph = read("graphs")
    require(graph["exact"], "encoder replay parity")
    times = {}
    for mode, launches in (("eager", 320), ("graph", 16)):
        require(trace["blt/encoder_" + mode]["launch_api_calls"] == launches, mode)
        batches = graph["timings"][mode]
        require(len(batches) == 9, mode)
        times[mode] = median(r["wall_ms_per_step"] for r in batches)
        require(times[mode] == graph["median_wall_ms_per_step"][mode], mode)
    print("Encoder speedup", times["eager"] / times["graph"])


if __name__ == "__main__":
    cache()
    precision()
    profiles()
