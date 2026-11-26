"""Count decoder query rows and eligible keys on recorded development proposal paths."""

import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path


def audit(rows):
    bands = defaultdict(Counter)
    names = set()
    for r in rows:
        if r["mode"] != "capture":
            continue
        name = r["prompt"]
        if name in names:
            raise ValueError("duplicate trace")
        names.add(name)
        band = bands[name.split("-")[1]]
        band["documents"] += 1
        cursor = 0
        for count, accepted, bonus in r["rounds"]:
            trace = r["tape"][cursor : cursor + count]
            if not 1 <= count <= 8 or len(trace) != count:
                raise ValueError("invalid round")
            start = trace[0][0]
            lengths = [t[0] for t in trace]
            if lengths != list(range(start, start + count)):
                raise ValueError("nonconsecutive inputs")
            cursor += count
            prefill = min(start, 128)
            band["rounds"] += 1
            band["calls"] += count
            band["sliding_recompute_rows"] += sum(min(n, 128) for n in lengths)
            band["fixed_start_recompute_rows"] += sum(prefill + i for i in range(count))
            band["cached_rows"] += prefill + count - 1
            for i in range(1, count):
                eligible = prefill + i
                band["append_queries"] += 1
                band["eligible_self_keys"] += eligible
                band["omittable_at_128_keys"] += max(0, eligible - 128)
                band["omittable_at_64_keys"] += max(0, eligible - 64)
        if cursor != len(r["tape"]):
            raise ValueError("incomplete trace")
    if names != {f"prose-{b}-{i:02}" for b in ("short", "long") for i in range(4)}:
        raise ValueError("unexpected split")
    return bands


if __name__ == "__main__":
    archive = (
        Path(__file__).resolve().parent.parent / "phase-a-bottleneck/requests.jsonl.gz"
    )
    with gzip.open(archive, "rt") as f:
        print(json.dumps(audit(map(json.loads, f)), indent=2))
