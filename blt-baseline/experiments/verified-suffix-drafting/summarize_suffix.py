"""Recompute paired completion times on fixed, equally weighted prompts."""
import hashlib
import json
import random
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ARMS = ("greedy", "local4", "hybrid4")


def summarize(rows):
    groups = {}
    for row in rows:
        if "arm" in row:
            key = row["prompt"], row["arm"], row["rep"]
            if key in groups:
                raise ValueError(f"duplicate sample {key}")
            groups[key] = row
    prompts = sorted({key[0] for key in groups})
    metrics = {}
    for prompt in prompts:
        reference = groups[prompt, "greedy", 0]["ids"]
        for arm in ARMS:
            samples = [groups[prompt, arm, rep] for rep in range(4)]
            if not all(s["exact"] and s["ids"] == reference for s in samples):
                raise ValueError(f"{prompt}: divergent {arm}")
        medians = {arm: statistics.median(groups[prompt, arm, rep]["elapsed"] for rep in range(1, 4))
                   for arm in ARMS}
        rounds = groups[prompt, "hybrid4", 1]["rounds"]
        copied = [r for r in rounds if r["copied"]]
        metrics[prompt] = dict(**medians, copy_rounds=len(copied), rounds=len(rounds),
                               copy_proposals=sum(r["proposed"] for r in copied),
                               copy_accepted=sum(r["accepted"] for r in copied))
    return metrics


def savings(values):
    return 100 * (1 - sum(row["hybrid4"] for row in values) / sum(row["local4"] for row in values))


def main():
    rows = list(map(json.loads, (ROOT / "requests.jsonl").read_text().splitlines()))
    if rows[0]["fresh_sha256"] != hashlib.sha256((ROOT / "fresh.json").read_bytes()).hexdigest():
        raise ValueError("fresh prompt manifest changed")
    if len(rows) != 217:
        raise ValueError("expected setup and 216 requests")
    metrics = summarize(rows)
    fresh_names = json.loads((ROOT / "fresh.json").read_text())
    if {p.removeprefix("fresh/") for p in metrics if p.startswith("fresh/")} != set(fresh_names):
        raise ValueError("fresh manifest incomplete")
    for name, row in metrics.items():
        print(name, *(f"{row[a]:.3f}" for a in ARMS), f'{savings([row]):+.1f}%')
    fresh = [row for p, row in metrics.items() if p.startswith("fresh/")]
    rng = random.Random(42)
    # Preserve the planned four prompts per domain in every bootstrap sample.
    by_domain = [[metrics["fresh/" + n] for n in fresh_names if n.startswith(domain)]
                 for domain in ("prose-", "code-", "hindi-")]
    draws = sorted(savings([r for group in by_domain for r in rng.choices(group, k=len(group))])
                   for _ in range(5000))
    print(f"Fresh completion time savings {savings(fresh):+.1f}%, bootstrap interval "
          f"[{draws[124]:+.1f}%, {draws[4874]:+.1f}%]")
    for name, group in zip(("Prose", "Code", "Hindi"), by_domain):
        print(name, f"{savings(group):+.1f}%")
    per_prompt = [savings([row]) for row in fresh]
    print(f"Median per-prompt savings {statistics.median(per_prompt):+.1f}%")
    print("Copied proposals accepted", sum(r["copy_accepted"] for r in fresh), "/",
          sum(r["copy_proposals"] for r in fresh))


if __name__ == "__main__":
    main()
