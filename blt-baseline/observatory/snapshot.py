"""Rebuild from public evidence. Only regenerating timeline bins needs private SQLite."""

import argparse
import gzip
import hashlib
import json
import sqlite3
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
BLT = HERE.parent
A6 = BLT / "reports/evidence/a100/a6"
T4 = BLT / "experiments/phase-a-heldout"


def comparisons():
    def read(model):
        with gzip.open(T4 / (model + ".jsonl.gz")) as f:
            return list(map(json.loads, f))

    native = [
        r
        for r in read("blt")
        if r.get("phase") == "request"
        and r["cap"] == 128
        and r["width"] == 8
        and r["rep"]
    ]
    pairs = []
    for q in read("qwen"):
        if q.get("rep") != 1 or "128" not in q["milestones"]:
            continue
        b = [r for r in native if r["prompt"] == q["prompt"]]
        if len(b) != 3:
            raise ValueError("Missing T4 replicates")
        times = [
            median(v["milestones"][size] + v["setup_s"] for v in b)
            for size in ("32", "128")
        ]
        pairs.append(
            [q["prompt"], *times, q["milestones"]["32"], q["milestones"]["128"]]
        )
    if len(pairs) != 47:
        raise ValueError("Incomplete T4 comparison")
    return pairs


def timeline(db, arm):
    start, stop = db.execute(
        "SELECT start,end FROM NVTX_EVENTS WHERE text=?", (f"blt/{arm}/request",)
    ).fetchone()

    if stop <= start:
        raise ValueError("Invalid request duration")

    def relative(t):
        return round((t - start) / 1e6, 5)

    blocks = []
    for kind in ("KERNEL", "MEMCPY", "MEMSET"):
        query = (
            f"SELECT start,end FROM CUPTI_ACTIVITY_KIND_{kind} WHERE end>? AND start<?"
        )
        blocks.extend(
            (max(start, a), min(stop, b)) for a, b in db.execute(query, (start, stop))
        )
    busy = []
    for a, b in sorted(blocks):
        if busy and a <= busy[-1][1]:
            busy[-1][1] = max(busy[-1][1], b)
        else:
            busy.append([a, b])
    # At 64x zoom there are still 256 measured bins in view.
    n = 16384
    step = (stop - start) / n
    occupancy = [0.0] * n
    for a, b in busy:
        lo, hi = (a - start) / step, (b - start) / step
        for j in range(int(lo), min(n, int(hi) + 1)):
            occupancy[j] += min(hi, j + 1) - max(lo, j)
    stages = {"busy": [round(f * 100) for f in occupancy]}
    for key in ("draft", "decoder"):
        stages[key] = [
            [relative(a), relative(b)]
            for a, b in db.execute(
                "SELECT start,end FROM NVTX_EVENTS WHERE text=? AND start>=? AND end<=? ORDER BY start",
                (f"blt/{arm}/{key}", start, stop),
            )
        ]
    return dict(ms=relative(stop), **stages)


def export_bins(path):
    manifest = json.loads((A6 / "manifest.json").read_text())
    if (
        hashlib.sha256(path.read_bytes()).hexdigest()
        != manifest["archive_sha256"]["result/a6.sqlite"]
    ):
        raise ValueError("Wrong SQLite for the pinned A6 capture")
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as db:
        lines = {
            name: timeline(db, name) for name in ("eager", "encoder", "decoder", "both")
        }
    (HERE / "timeline.json").write_text(json.dumps(lines, separators=(",", ":")) + "\n")


def build():
    trace = json.loads((A6 / "trace.json").read_text())
    lines = json.loads((HERE / "timeline.json").read_text())
    for arm, t in lines.items():
        mean = sum(t["busy"]) / len(t["busy"]) / 100
        if (
            abs(mean * t["ms"] - trace[f"blt/{arm}/request"]["gpu_active_ns"] / 1e6)
            > 0.2
        ):
            raise ValueError("Timeline mismatch")
    rows = map(json.loads, (A6 / "requests.jsonl").read_text().splitlines())
    samples = [
        [r["prompt"], r["rep"], r["arm"], r["elapsed"], r["first_visible_s"]]
        for r in rows
        if r["phase"] == "timing" and r["rep"]
    ]
    if len(samples) != 128:
        raise ValueError("Incomplete A6 archive")
    payload = dict(trace=trace, lines=lines, samples=samples, pairs=comparisons())
    encoded = json.dumps(payload, separators=(",", ":")).replace("<", "\\u003c")
    return (HERE / "template.html").read_text().replace("/*DATA*/", encoded).encode()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sqlite", type=Path)
    parser.add_argument("--out", type=Path, default=HERE / "index.html")
    args = parser.parse_args()
    if args.sqlite:
        export_bins(args.sqlite)
    args.out.write_bytes(build())
