"""Read-only projection of experiment output. Also runs over SSH via stdin."""

import json
import math
import os
import re
import subprocess
import time
from collections import deque
from pathlib import Path

FILES = {"progress.log", "result.json", "summary.json", "trace.json", "run.json"}
EVENTS = {"preflight", "smoke", "profile", "timing", "all arms done", "FAILED"}
LABEL = re.compile(r"[A-Za-z0-9_./ +%-]{1,96}")


def label(raw, default=""):
    return raw if isinstance(raw, str) and LABEL.fullmatch(raw) else default


def number(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def observe(folder, files):
    names = {f.name for f in files}

    def read(name):
        return json.loads((folder / name).read_text()) if name in names else {}

    status = read("run.json")
    result = read("result.json")
    phase = label(status.get("status") or result.get("status"), "Recorded")
    if "progress.log" in names:
        with (folder / "progress.log").open() as log:
            for line in log:
                if line.endswith("\n"):
                    message = line.strip()
                    if message not in EVENTS:
                        message = message.partition(" ")[2]
                    if message in EVENTS:
                        phase = message
    if phase == "all arms done":
        phase = "COMPLETED"
    if status.get("status") == "COMPLETED" and phase != "FAILED":
        phase = "COMPLETED"
    if result.get("status") in {"FAILED", "BLOCKED", "CANCELLED"}:
        phase = result["status"]
    if status.get("status") in {"FAILED", "CANCELLED"}:
        phase = status["status"]
    recent = deque(maxlen=48)
    counts = {}
    failed = False
    latest = {}
    totals = {}

    def record(row, series):
        nonlocal latest
        elapsed = next(
            (
                row[k]
                for k in ("elapsed", "seconds", "elapsed_s", "elapsed_seconds")
                if number(row.get(k))
            ),
            None,
        )
        if elapsed is None:
            return
        arm = label(row.get("arm") or row.get("mode"), series)
        latest = dict(
            arm=arm,
            elapsed=elapsed,
            rep=row.get("rep") if number(row.get("rep")) else None,
        )
        if row.get("rep") == 0 or row.get("warmup"):
            return
        recent.append([arm, elapsed])
        group = totals.setdefault(arm, [0, 0])
        group[0] += 1
        group[1] += elapsed

    # Native CLI stores the synchronized benchmark samples inside each case.
    cases = result.get("performance")
    if isinstance(cases, list):
        for case in cases:
            context, batch = case.get("actual_context_bytes"), case.get("batch_size")
            if number(context) and number(batch):
                for sample in case.get("samples", []):
                    record(sample, f"{context} B / batch {batch}")
                    counts["native samples"] = counts.get("native samples", 0) + 1

    for path in sorted(files, key=lambda p: p.stat().st_mtime_ns):
        if path.suffix != ".jsonl":
            continue
        count = 0
        with path.open("rb") as f:
            for line in f:
                if not line.endswith(b"\n") or not line.strip():
                    continue
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError("expected object")
                count += 1
                failed |= bool(row.get("error")) or row.get("exact") is False
                if path.name in ("smoke.jsonl", "profile.jsonl"):
                    continue
                record(row, label(path.stem, "request"))
        counts[label(path.stem, "observations")] = count
    if failed:
        phase = "FAILED"
    stages = {}
    for key, values in read("trace.json").items():
        if label(key) and isinstance(values, dict) and number(values.get("wall_ns")):
            stages[key] = {
                k: values[k]
                for k in ("wall_ns", "gpu_active_ns", "launch_api_calls")
                if number(values.get(k))
            }
    metrics = {}
    if number(status.get("runtime_s")):
        metrics["runtime_s"] = status["runtime_s"]
    for source in (read("summary.json"), result):
        for k, v in source.items():
            if label(k) and number(v):
                metrics[k] = v
    return dict(
        phase=phase,
        counts=counts,
        recent=list(recent),
        totals=totals,
        stages=stages,
        metrics=metrics,
        updated=max(p.stat().st_mtime for p in files),
        **latest,
    )


def scan(roots, cache):
    runs = []
    active = set()
    for prefix, root in roots:
        if not root.is_dir() or root.is_symlink():
            continue
        for dirname, dirs, names in os.walk(root):
            folder = Path(dirname)
            dirs[:] = [
                d
                for d in dirs
                if not d.startswith(".")
                and d not in ("__pycache__", "checkpoints", "vendor", "node_modules")
            ]
            files = [
                folder / n
                for n in sorted(names)
                if (
                    n in FILES
                    or n.endswith(".jsonl")
                    and n not in ("workload.jsonl", "a100_oracle.jsonl")
                )
                and not (folder / n).is_symlink()
                and (folder / n).is_file()
            ]
            if not files or folder in active:
                continue
            active.add(folder)
            rel = folder.relative_to(root)
            name = prefix if not rel.parts else f"{prefix}/{rel}"
            try:
                stamp = [
                    (p.name, p.stat().st_mtime_ns, p.stat().st_size) for p in files
                ]
                if folder not in cache or cache[folder][0] != stamp:
                    cache[folder] = (stamp, dict(name=name, **observe(folder, files)))
                row = cache[folder][1]
            except (OSError, ValueError, TypeError, AttributeError, OverflowError):
                cache.pop(folder, None)
                row = dict(phase="Unreadable", updated=0)
            runs.append({**row, "name": name})
    for folder in cache.keys() - active:
        del cache[folder]
    return sorted(runs, key=lambda r: r["updated"], reverse=True)


def sample_gpu():
    try:
        values = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            timeout=4,
            text=True,
        )
        return [time.time(), *map(int, values.splitlines()[0].split(","))]
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


if __name__ == "__main__":
    base = Path("/workspace/blt-a100")
    roots = [
        ("SSH · result", base / "result"),
        ("SSH · runs", base / "blt-baseline/runs"),
    ]
    print(json.dumps(dict(runs=scan(roots, {}), gpu=sample_gpu()), allow_nan=False))
