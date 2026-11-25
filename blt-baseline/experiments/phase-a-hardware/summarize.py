"""Verify run completeness and recompute the Phase A measurements from raw records."""

import hashlib
import json
import math
import statistics
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def records(path):
    return [json.loads(line) for line in (ROOT / path).read_text().splitlines()]


def p95(values):
    return sorted(values)[math.ceil(0.95 * len(values)) - 1]


def main():
    prompts = json.loads((ROOT / "fresh.json").read_text())
    manifest = json.loads((ROOT / "manifest.json").read_text())
    cells = Counter((r["domain"], r["band"], r["split"]) for r in manifest)
    assert len(cells) == 12 and len({r["prompt_sha256"] for r in manifest}) == 72
    assert len({(r["domain"], r["source_id"]) for r in manifest}) == 72
    assert all(n == (4 if key[-1] == "development" else 8) for key, n in cells.items())
    selected = {
        r["id"]
        for r in manifest
        if r["split"] == "development" and r["id"].endswith("-00")
    }
    blt = records("blt-results.jsonl")
    original = {r["prompt"]: r for r in blt if r["event"] == "padded"}
    assert set(original) == set(prompts) and all(
        r["same_as_archive"] for r in original.values()
    )
    assert sum(r["matched"] for r in blt if r["event"] == "patch_check") == 48
    cached = [r for r in blt if r["event"] == "cached"]
    assert {(r["rep"], r["prompt"]) for r in cached} == {
        (i, p) for p in prompts for i in range(4)
    }
    assert len(cached) == 48 and all(
        r["exact"] and r["ids"] == original[r["prompt"]]["ids"] for r in cached
    )
    q = records("qwen-run/requests.jsonl")
    assert (
        q[0]["prompts_sha256"]
        == hashlib.sha256((ROOT / "fresh.json").read_bytes()).hexdigest()
    )
    out = {
        "padded_total_s": sum(r["seconds"] for r in original.values()),
        "guarded_total_median_s": sum(
            statistics.median(
                r["seconds"] for r in cached if r["prompt"] == p and r["rep"]
            )
            for p in prompts
        ),
        "vllm": {},
    }
    base = {r["prompt"]: r["output"] for r in q if r["event"] == "warmup"}
    for c in (1, 2, 4, 8):
        rs = [r for r in q if r["event"] == "request" and r["concurrency"] == c]
        waves = [r for r in q if r["event"] == "wave" and r["concurrency"] == c]
        assert len(rs) == 36 and len(waves) == 3
        assert {(r["rep"], r["prompt"]) for r in rs} == {
            (i, p) for p in prompts for i in range(3)
        }
        duration = sum(w["seconds"] for w in waves)
        assert all(r["output_bytes"] == len(r["output"].encode()) for r in rs)
        out["vllm"][c] = dict(
            req_s=len(rs) / duration,
            byte_s=sum(r["output_bytes"] for r in rs) / duration,
            p95_visible_ms=1000 * p95([r["first_visible_s"] for r in rs]),
            p95_request_ms=1000 * p95([r["seconds"] for r in rs]),
            output_byte_range=[
                min(r["output_bytes"] for r in rs),
                max(r["output_bytes"] for r in rs),
            ],
            changed_outputs=sum(r["output"] != base[r["prompt"]] for r in rs),
        )
    a = records("blt-calibration.jsonl")
    b = [
        r
        for r in records("qwen-calibration/requests.jsonl")
        if r["event"] == "calibration"
    ]
    assert len(b) == 12 and {(r["prompt"], r["rep"]) for r in b} == {
        (p, i) for p in selected for i in range(2)
    }
    assert set(r["prompt"] for r in a) == selected
    out["blt_calibration_complete"] = len(a) == 36 and all(r["exact"] for r in a)
    out["blt_divergences"] = [
        (r["prompt"], r["cap"], r["width"]) for r in a if not r["exact"]
    ]
    out["calibration_observations"] = len(a)
    out["calibration"] = {}
    for p in sorted(selected):
        qrow = next(r for r in b if r["prompt"] == p and r["rep"] == 1)
        row = {"qwen": qrow["milestones"].get("32")}
        for r in a:
            if (r["prompt"], r["cap"]) == (p, 128):
                ready = r["milestones"].get("32")
                row[f"blt_w{r['width']}"] = (
                    None if ready is None else ready + r["setup_s"]
                )
        out["calibration"][p] = row
    scores = {}
    for system in ("blt", "qwen"):
        rows = records(system + "-scores.jsonl")
        assert len(rows) == 6 and {r["id"] for r in rows} == selected
        scores[system] = {r["id"]: r for r in rows}
    for name in selected:
        left, right = scores["blt"][name], scores["qwen"][name]
        assert all(
            left[k] == right[k]
            for k in ("target_bytes", "target_sha256", "prefix_sha256")
        )
    out["conditional_bpb"] = {}
    for system, by_id in scores.items():
        values = list(by_id.values())
        out["conditional_bpb"][system] = sum(r["nll_nats"] for r in values) / (
            math.log(2) * sum(r["target_bytes"] for r in values)
        )
    out["scored_bytes"] = sum(r["target_bytes"] for r in scores["blt"].values())
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
