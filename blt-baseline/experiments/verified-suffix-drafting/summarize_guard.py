"""Check the saved guard experiment and report paired complete-request medians."""
import json
import statistics
from pathlib import Path

rows = list(map(json.loads, Path(__file__).with_name("guard-reuse.jsonl").read_text().splitlines()))
events = {"prefill", "draft", "correct", "ambiguous_suffix", "truncate", "eos", "reset"}
for prompt in ("prose-platform", "hindi-school", "hindi-bus"):
    sample = [r for r in rows if r["prompt"] == prompt]
    checks = [r for r in sample if r["event"] != "timing"]
    assert len(checks) == len(events) and {r["event"] for r in checks} == events
    assert all(r["exact"] for r in checks)
    assert next(r for r in checks if r["event"] == "ambiguous_suffix")["fallback"] == 1
    costs = []
    ids = None
    for policy in ("IncrementalEntropy", "GuardedPrefixEntropy"):
        runs = [r for r in sample if r.get("policy") == policy]
        assert sorted(r["rep"] for r in runs) == [0, 1, 2, 3]
        if ids is None:
            ids = runs[0]["ids"]
        assert all(r["ids"] == ids for r in runs)
        timed = [r for r in runs if r["rep"]]
        costs.append(statistics.median(r["seconds"] for r in timed))
        print(prompt, policy, round(costs[-1], 3), "seconds,",
              round(1000 * statistics.median(r["first_visible_s"] for r in timed)), "ms visible,",
              runs[-1]["fallbacks"], "fallbacks,", runs[-1]["reuses"], "reuses")
    print(f"  {costs[0]/costs[1]:.2f}x")
