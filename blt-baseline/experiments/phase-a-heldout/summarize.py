"""Independently validate held-out coverage and derive paired Phase A metrics."""

import argparse
import gzip
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

from evaluate import MANIFEST_SHA


def rows(path):
    reader = gzip.open if path.suffix == ".gz" else open
    with reader(path, "rt", encoding="utf-8") as f:
        return list(map(json.loads, f))


def p95(values):
    return sorted(values)[math.ceil(0.95 * len(values)) - 1] if values else None


def analyze(manifest, blt, qwen):
    if hashlib.sha256(manifest.read_bytes()).hexdigest() != MANIFEST_SHA:
        raise ValueError("unrecognized manifest")
    docs = {
        r["id"]: r
        for r in json.loads(manifest.read_text())
        if r["split"] == "evaluation"
    }
    names = sorted(docs)
    oracle = {}
    trials = {}
    differences = []
    for r in blt:
        n = r["prompt"]
        if n not in docs:
            raise ValueError("unexpected prompt")
        if r["phase"] == "oracle":
            if n in oracle or not 1 <= len(r["ids"]) <= 128:
                raise ValueError("invalid oracle")
            oracle[n] = r["ids"]
            continue
        key = (n, r["cap"], r["width"], r["rep"])
        if r["phase"] != "request" or key in trials:
            raise ValueError("invalid request key")
        trials[key] = r
        gold = oracle[n][: r["cap"]]
        if (r["ids"] == gold) != r["exact"]:
            raise ValueError("recorded verdict differs from sequence")
        if not r["exact"]:
            offset = next(
                (i for i, (x, y) in enumerate(zip(gold, r["ids"])) if x != y),
                min(len(gold), len(r["ids"])),
            )
            differences.append(
                dict(
                    key=key,
                    index=offset,
                    gold=gold[offset : offset + 1],
                    actual=r["ids"][offset : offset + 1],
                )
            )
        if sum(s >= 4 for s in r["ids"]) != r["raw_bytes"]:
            raise ValueError("incorrect payload byte count")
    if set(oracle) != set(names) or set(trials) != {
        (n, c, w, i) for n in names for c in (32, 128) for w in (1, 8) for i in range(4)
    }:
        raise ValueError("incomplete BLT matrix")

    q = {}
    for r in qwen:
        if r["event"] == "ready":
            continue
        key = (r["prompt"], r["rep"])
        if (
            key in q
            or r["event"] != "calibration"
            or len(r["output"].encode()) != r["output_bytes"]
        ):
            raise ValueError("invalid vLLM row")
        q[key] = r
    if set(q) != {(n, i) for n in names for i in (0, 1)}:
        raise ValueError("incomplete vLLM matrix")
    cells = {}
    widths = {}
    for w in (1, 8):
        samples = [r for (n, c, arm, i), r in trials.items() if arm == w and i]
        cells[w] = {
            (n, c): median(trials[n, c, w, i]["elapsed"] for i in (1, 2, 3))
            for n in names
            for c in (32, 128)
        }
        visible = [
            r["first_visible_s"] + r["setup_s"]
            for r in samples
            if r["first_visible_s"] is not None
        ]
        widths[w] = dict(
            paired_time_s=sum(cells[w].values()),
            bytes_per_s=sum(r["raw_bytes"] for r in samples)
            / sum(r["elapsed"] for r in samples),
            median_completion_s={
                c: median(cells[w][n, c] for n in names) for c in (32, 128)
            },
            p95_visible_s=p95(visible),
            missing_visible=len(samples) - len(visible),
            peak_allocated_bytes=max(r["peak_bytes"] for r in samples),
            checked=sum(r["checked"] for r in samples),
            changed=sum(r["changed"] for r in samples),
        )

    def savings(sample):
        return 1 - sum(cells[8][n, c] for n in sample for c in (32, 128)) / sum(
            cells[1][n, c] for n in sample for c in (32, 128)
        )

    strata = defaultdict(list)
    for n in names:
        strata[docs[n]["domain"], docs[n]["band"]].append(n)
    rng = random.Random(42)
    draws = sorted(
        savings(
            [n for group in strata.values() for n in rng.choices(group, k=len(group))]
        )
        for _ in range(5000)
    )
    common = {}
    for budget in ("32", "128"):
        seen = [
            n
            for n in names
            if budget in q[n, 1]["milestones"]
            and all(
                budget in trials[n, 128, w, i]["milestones"]
                for w in (1, 8)
                for i in (1, 2, 3)
            )
        ]
        system_times = {"qwen": {n: q[n, 1]["milestones"][budget] for n in seen}}
        for w in (1, 8):
            system_times[str(w)] = {
                n: median(
                    trials[n, 128, w, i]["milestones"][budget]
                    + trials[n, 128, w, i]["setup_s"]
                    for i in (1, 2, 3)
                )
                for n in seen
            }
        common[budget] = dict(
            documents=len(seen),
            excluded=sorted(set(names) - set(seen)),
            median_s={
                w: median(t.values()) if seen else None for w, t in system_times.items()
            },
            median_paired_width8_over_qwen=median(
                system_times["8"][n] / system_times["qwen"][n] for n in seen
            )
            if seen
            else None,
            qwen_faster_than_width8=sum(
                system_times["qwen"][n] < system_times["8"][n] for n in seen
            ),
        )
    speed = savings(names)
    visible_ratio = widths[8]["p95_visible_s"] / widths[1]["p95_visible_s"]
    return dict(
        documents=len(names),
        blt_warmups=192,
        blt_measured=576,
        oracle_symbols=sum(map(len, oracle.values())),
        mismatch_requests=len(differences),
        mismatch_documents=sorted({d["key"][0] for d in differences}),
        differences=differences,
        widths=widths,
        completion_saving=speed,
        bootstrap_interval=[draws[124], draws[4874]],
        startup_ratio=visible_ratio,
        width8_faster_documents=sum(savings([n]) > 0 for n in names),
        by_cell_saving={f"{d}-{b}": savings(group) for (d, b), group in strata.items()},
        confirmed=not differences
        and speed >= 0.1
        and visible_ratio <= 1.1
        and widths[8]["missing_visible"] == widths[1]["missing_visible"],
        milestones=common,
        qwen_warm_measured_output_changes=[
            n for n in names if q[n, 1]["output"] != q[n, 0]["output"]
        ],
        qwen_stop_counts=dict(Counter(q[n, 1]["stop"] for n in names)),
        qwen_first_visible_p95_s=p95(
            [
                q[n, 1]["first_visible_s"]
                for n in names
                if q[n, 1]["first_visible_s"] is not None
            ]
        ),
        qwen_missing_visible=sum(q[n, 1]["first_visible_s"] is None for n in names),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "blt", "qwen"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    print(json.dumps(analyze(a.manifest, rows(a.blt), rows(a.qwen)), indent=2))
