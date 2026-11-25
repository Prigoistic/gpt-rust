"""Guard and width decision matrix. Run from the pinned Phase A runtime directory."""

import argparse
import hashlib
import json
import math
import random
import statistics
import sys
from pathlib import Path
from time import perf_counter

import torch
from blt_baseline.evidence import Config
from blt_baseline.native import NativeBLT

base = Path("blt-baseline/experiments")
sys.path[:0] = [str(Path("stream-checked").resolve())] + [
    str((base / d).resolve())
    for d in ("incremental-cache", "global-patch-cache", "verified-suffix-drafting")
]
from probe import IncrementalEntropy  # noqa: E402
from guarded_prefix import GuardedPrefixEntropy  # noqa: E402
from global_cache import cached_request  # noqa: E402
from visible_first import run  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--repair-screen",
        type=Path,
        help="time the repaired target after all 192 parity checks pass",
    )
    args = parser.parse_args()
    manifest = Path("manifest.json").read_bytes()
    assert (
        hashlib.sha256(manifest).hexdigest()
        == "0387da64ede9e563865cbed1de6f41dce5a4187861fdb90f3fe493aa1f8d998e"
    )
    selected = {r["id"]: r for r in json.loads(manifest) if r["split"] == "development"}
    docs = {}
    for line in Path("workload.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r["id"] in selected:
            assert (
                hashlib.sha256(r["text"].encode()).hexdigest()
                == selected[r["id"]]["prompt_sha256"]
            )
            docs[r["id"]] = r["text"]
    assert len(docs) == 24
    names = sorted(docs)
    random.Random(42).shuffle(names)
    native = NativeBLT(Config.load(Path("blt-config.json").resolve()))
    eos = native.model.eos_id
    runner = run
    if args.repair_screen:
        from repair import ReferenceSelection, load_runner

        runner = load_runner()
    out = args.out
    out.mkdir(exist_ok=False)
    gold = {}
    measurements = {}
    with (out / "requests.jsonl").open("x") as f:

        def emit(row):
            print(json.dumps(row), file=f, flush=True)

        def trial(name, cap, width, guard, rep, phase):
            torch.cuda.synchronize()
            start = perf_counter()
            request = cached_request(native)
            cls = GuardedPrefixEntropy if guard == "reuse" else IncrementalEntropy
            request.patcher = cls(native.patcher.native)
            setup = perf_counter() - start
            options = {}
            if args.repair_screen:
                selector = ReferenceSelection(native, 0.0625)
                options["select_ids"] = selector
            result = runner(request, docs[name], width, cap, eos_id=eos, **options)
            elapsed = perf_counter() - start
            ids = result["ids"]
            expected = gold[name][:cap]
            exact = ids == expected
            row = dict(
                prompt=name,
                cap=cap,
                width=width,
                guard=guard,
                rep=rep,
                phase=phase,
                elapsed=elapsed,
                setup_s=setup,
                fallbacks=request.patcher.fallback_rows,
                reuses=getattr(request.patcher, "reuses", 0),
                exact=exact,
                **result,
            )
            if args.repair_screen:
                row.update(
                    checked=selector.checked,
                    changed=selector.changed,
                    margin=selector.margin,
                )
            emit(row)
            if not exact:
                raise ValueError(
                    f"first divergence: {name} cap={cap} width={width} guard={guard}"
                )
            measurements[name, cap, width, guard, rep] = row

        # Validate both guard modes and all cached widths before interpreting timings.
        if args.repair_screen:
            screen = [
                json.loads(line) for line in args.repair_screen.read_text().splitlines()
            ]
            for row in screen:
                if row["phase"] == "native_oracle":
                    if row["prompt"] in gold:
                        raise ValueError("duplicate native oracle")
                    gold[row["prompt"]] = row["ids"]
            if set(gold) != set(names):
                raise ValueError("repair screen lacks exact 24-document oracle set")
            required = {
                (n, c, w, g)
                for n in names
                for c in (32, 128)
                for w, g in ((1, "reuse"), (4, "reuse"), (8, "reuse"), (4, "original"))
            }
            for row in screen:
                if row["phase"] == "repair_screen":
                    n, c, w, g = (
                        row[key] for key in ("prompt", "cap", "width", "guard")
                    )
                    if (
                        not row["exact"]
                        or row["ids"] != gold[n][:c]
                        or row["margin"] != 0.0625
                    ):
                        raise ValueError("inadmissible repair result")
                    required.remove((n, c, w, g))
                    row = dict(row, phase="parity_warmup", rep=0)
                elif row["phase"] != "native_oracle":
                    raise ValueError("unknown parity record")
                emit(row)
            if required:
                raise ValueError("missing repair checks")
        else:
            for name in names:
                start = perf_counter()
                ids = native.generate([docs[name]], 128)["ids"][0]
                if eos in ids:
                    ids = ids[: ids.index(eos) + 1]
                gold[name] = ids
                emit(
                    dict(
                        phase="native_oracle",
                        prompt=name,
                        ids=ids,
                        elapsed=perf_counter() - start,
                    )
                )
                for cap in (128, 32):
                    for width, guard in (
                        (1, "reuse"),
                        (4, "reuse"),
                        (8, "reuse"),
                        (4, "original"),
                    ):
                        trial(name, cap, width, guard, 0, "parity_warmup")
        for i, name in enumerate(names):
            for cap in (32, 128):
                for rep in (1, 2, 3):
                    arms = ["original", "reuse"]
                    if (i + rep) % 2:
                        arms.reverse()
                    for guard in arms:
                        trial(name, cap, 4, guard, rep, "guard")

        def grouped(guard, no_hit=False):
            values = []
            for name in names:
                for cap in (32, 128):
                    if no_hit and any(
                        measurements[name, cap, 4, "original", rep]["fallbacks"]
                        for rep in (1, 2, 3)
                    ):
                        continue
                    values.append(
                        statistics.median(
                            measurements[name, cap, 4, guard, rep]["elapsed"]
                            for rep in (1, 2, 3)
                        )
                    )
            return sum(values)

        def p95(guard):
            times = [
                r["first_visible_s"] + r["setup_s"]
                for r in measurements.values()
                if r["phase"] == "guard"
                and r["guard"] == guard
                and r["first_visible_s"] is not None
            ]
            return sorted(times)[math.ceil(0.95 * len(times)) - 1]

        no_hit = grouped("original", True)
        no_hit_ratio = grouped("reuse", True) / no_hit if no_hit else None
        choice = (
            "reuse"
            if (
                no_hit_ratio is not None
                and no_hit_ratio <= 1.05
                and grouped("reuse") < grouped("original")
                and p95("reuse") <= 1.1 * p95("original")
            )
            else "original"
        )
        emit(
            dict(
                phase="guard_decision",
                choice=choice,
                no_hit_ratio=no_hit_ratio,
                aggregate_ratio=grouped("reuse") / grouped("original"),
                startup_ratio=p95("reuse") / p95("original"),
            )
        )
        for i, name in enumerate(names):
            for cap in (32, 128):
                arms = [1, 4, 8]
                for rep in range(4):
                    k = (rep + i) % 3
                    for width in arms[k:] + arms[:k]:
                        trial(name, cap, width, choice, rep, "width")


if __name__ == "__main__":
    main()
