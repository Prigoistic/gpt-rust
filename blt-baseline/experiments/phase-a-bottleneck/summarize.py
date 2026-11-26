"""Validate matched experiments and summarize wall time and inclusive CUDA intervals."""

import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path
from statistics import median


def analyze(rows, gold):
    by_prompt = defaultdict(dict)
    for r in rows:
        n = r["prompt"]
        k = (r["mode"], r["width"], r["rep"])
        if n not in gold or r["ids"] != gold[n] or k in by_prompt[n]:
            raise ValueError("unexpected, duplicate or divergent request")
        by_prompt[n][k] = r
    names = {f"prose-{b}-{i:02}" for b in ("short", "long") for i in range(4)}
    expected = {("capture", 8, 0), ("profile", 8, 0), ("profile", 1, 0)} | {
        (m, 8, i) for m in ("live", "replay_draft", "replay_decoder") for i in (1, 2, 3)
    }
    if set(by_prompt) != names:
        raise ValueError("incomplete development split")
    for n, samples in by_prompt.items():
        if set(samples) != expected:
            raise ValueError("incomplete design")
        trace = samples["capture", 8, 0]
        if len(trace["tape"]) != sum(t[0] for t in trace["rounds"]):
            raise ValueError("capture tape is incomplete")
        if any(
            (r["rounds"], r["reference_calls"], r["fallbacks"])
            != (trace["rounds"], trace["reference_calls"], trace["fallbacks"])
            for r in samples.values()
            if r["width"] == 8
        ):
            raise ValueError("verification or fallback work changed")

    bands = {}
    for band in ("short", "long"):
        group = [s for n, s in sorted(by_prompt.items()) if n.split("-")[1] == band]
        modes = ("live", "replay_decoder", "replay_draft")
        times = {
            m: sum(median(s[m, 8, i]["elapsed"] for i in (1, 2, 3)) for s in group)
            for m in modes
        }
        profiles = {}
        for width in (1, 8):
            runs = [s["profile", width, 0] for s in group]
            labels = sorted(set().union(*(r["stages"] for r in runs)))
            profiles[width] = dict(
                wall_s=sum(r["elapsed"] for r in runs),
                stage_s={
                    k: sum(r["stages"].get(k, {}).get("ms", 0) for r in runs) / 1000
                    for k in labels
                },
                calls={
                    k: sum(r["stages"].get(k, {}).get("calls", 0) for r in runs)
                    for k in labels
                },
            )
        captures = [s["capture", 8, 0] for s in group]
        lengths = [length for r in captures for length, _ in r["tape"]]
        bands[band] = dict(
            docs=len(group),
            prefix_bytes=[r["input_bytes"] for r in captures],
            proposal_calls=len(lengths),
            processed_draft_positions=sum(lengths),
            mean_draft_input=sum(lengths) / len(lengths),
            times_s=times,
            decoder_bypass_saving=1 - times["replay_decoder"] / times["live"],
            draft_bypass_saving=1 - times["replay_draft"] / times["live"],
            profile=profiles,
        )
    return bands


def analyze_window(rows, gold):
    samples = {}
    for r in rows:
        key = r["prompt"], r["mode"], r["rep"]
        if key in samples or r["ids"] != gold.get(r["prompt"]):
            raise ValueError("invalid window control")
        samples[key] = r
    result = {}
    names = [f"prose-{b}-{i:02}" for b in ("short", "long") for i in range(4)]
    if set(samples) != {
        (n, mode, rep)
        for n in names
        for mode in ("full", "window128")
        for rep in range(4)
    }:
        raise ValueError("incomplete window comparison")
    for band in ("short", "long"):
        group = [n for n in names if n.split("-")[1] == band]
        arms = {}
        for mode in ("full", "window128"):
            times = {
                n: median(samples[n, mode, rep]["elapsed"] for rep in (1, 2, 3))
                for n in group
            }
            rounds = [t for n in group for t in samples[n, mode, 1]["rounds"]]
            arms[mode] = dict(
                paired_time_s=sum(times.values()),
                doc_time_s=times,
                rounds=len(rounds),
                proposed=sum(t["proposed"] for t in rounds),
                accepted=sum(t["accepted"] for t in rounds),
            )
        arms["saving"] = (
            1 - arms["window128"]["paired_time_s"] / arms["full"]["paired_time_s"]
        )
        result[band] = arms
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("requests", type=Path)
    p.add_argument("oracles", type=Path)
    p.add_argument("--window", type=Path)
    a = p.parse_args()
    reader = gzip.open if a.requests.suffix == ".gz" else open
    with reader(a.requests, "rt") as f, a.oracles.open() as refs:
        gold = {
            r["prompt"]: r["ids"]
            for r in map(json.loads, refs)
            if r["phase"] == "native_oracle"
        }
        summary = {"trace": analyze(list(map(json.loads, f)), gold)}
    if a.window:
        reader = gzip.open if a.window.suffix == ".gz" else open
        with reader(a.window, "rt") as f:
            summary["window"] = analyze_window(list(map(json.loads, f)), gold)
    print(json.dumps(summary, indent=2))
