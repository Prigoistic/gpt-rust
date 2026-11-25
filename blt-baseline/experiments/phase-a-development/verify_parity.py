"""Verify observed output IDs and summarize the original and repaired parity gates."""

import argparse
import json
from collections import Counter
from pathlib import Path


def records(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def verify(original, repaired, manifest, fixture):
    names = {r["id"] for r in manifest if r["split"] == "development"}
    checks = ((1, "reuse"), (4, "reuse"), (8, "reuse"), (4, "original"))
    required = {(n, c, w, g) for n in names for c in (32, 128) for w, g in checks}
    originals = {}
    summary = {}
    for phase, rows in (("original", original), ("repaired", repaired)):
        gold = {}
        seen = set()
        failures = []
        changed = Counter()
        refs = 0
        for row in rows:
            name = row["prompt"]
            if name not in names:
                raise ValueError("non-development document in parity screen")
            if row["phase"] == "native_oracle":
                if name in gold or (
                    name in originals and originals[name] != row["ids"]
                ):
                    raise ValueError("conflicting oracle records")
                gold[name] = row["ids"]
                continue
            key = (name, row["cap"], row["width"], row["guard"])
            if key not in required or key in seen:
                raise ValueError("unexpected parity check")
            seen.add(key)
            exact = row["ids"] == gold[name][: row["cap"]]
            if exact != row["exact"]:
                raise ValueError("recorded verdict disagrees with output IDs")
            if not exact:
                failures.append(key)
            if row.get("changed", 0):
                changed[name] += row["changed"]
            refs += row.get("checked", 0)
        if phase == "original":
            originals = gold
            row = rows[-1]
            expected = gold[row["prompt"]]
            offset = next(
                i
                for i, pair in enumerate(zip(expected, row["ids"]))
                if pair[0] != pair[1]
            )
            if failures != [
                (fixture["prompt"], fixture["cap"], fixture["width"], "reuse")
            ] or (offset, expected[:offset], expected[offset], row["ids"][offset]) != (
                fixture["offset"],
                fixture["gold_prefix"],
                fixture["expected"],
                fixture["actual"],
            ):
                raise ValueError("fixture differs from observed failure")
        summary[phase] = dict(
            documents=len(gold),
            checks=len(seen),
            passes=len(seen) - len(failures),
            failures=failures,
            all_cells_checked=seen == required,
            reference_positions=refs,
            changed_by_prompt=dict(changed),
        )
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("original", "repaired", "manifest", "fixture"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    print(
        json.dumps(
            verify(
                records(a.original),
                records(a.repaired),
                json.loads(a.manifest.read_text()),
                json.loads(a.fixture.read_text()),
            ),
            indent=2,
        )
    )
