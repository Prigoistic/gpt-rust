"""Development-only parity screen of full-prefix arbitration for close target logits."""

import argparse
import hashlib
import json
import sys
from pathlib import Path


class ReferenceSelection:
    def __init__(self, native, margin):
        self.native = native
        self.margin = margin
        self.checked = 0
        self.changed = 0

    def __call__(self, scores, buffer, start):
        values = scores.topk(2, dim=-1).values.float()
        close = (
            (values[:, 0] - values[:, 1] <= self.margin).nonzero().flatten().tolist()
        )
        chosen = scores.argmax(-1).tolist()
        for index in close:
            # Only this prefix can influence the target for this position.
            # A discarded proposal never mutates either model's committed state.
            reference, _ = self.native.next_logits(buffer[:, : start + index + 1])
            symbol = reference[0].argmax().item()
            self.checked += 1
            self.changed += int(symbol != chosen[index])
            chosen[index] = symbol
        return chosen


def load_runner():
    sys.path.insert(0, str(Path(__file__).resolve().parent / "repair-stream"))
    from visible_repair import run

    return run


def main():
    from development import (
        Config,
        GuardedPrefixEntropy,
        IncrementalEntropy,
        NativeBLT,
        cached_request,
    )

    run = load_runner()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("records", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    rows = list(map(json.loads, args.records.read_text().splitlines()))
    (failed,) = [r for r in rows if r.get("exact") is False]
    # Challenge the observed failure and all completed original controls first.
    names = [failed["prompt"]] + [
        r["prompt"]
        for r in rows
        if r["phase"] == "native_oracle" and r["prompt"] != failed["prompt"]
    ]
    gold = {r["prompt"]: r["ids"] for r in rows if r["phase"] == "native_oracle"}

    manifest_bytes = Path("manifest.json").read_bytes()
    if (
        hashlib.sha256(manifest_bytes).hexdigest()
        != "0387da64ede9e563865cbed1de6f41dce5a4187861fdb90f3fe493aa1f8d998e"
    ):
        raise ValueError("unexpected workload manifest")
    selected = {
        r["id"]: r["prompt_sha256"]
        for r in json.loads(manifest_bytes)
        if r["split"] == "development"
    }
    docs = {
        r["id"]: r["text"]
        for r in map(json.loads, Path("workload.jsonl").read_text().splitlines())
        if r["id"] in selected
    }
    if (
        len(docs) != 24
        or not set(names) <= docs.keys()
        or any(
            hashlib.sha256(t.encode()).hexdigest() != selected[n]
            for n, t in docs.items()
        )
    ):
        raise ValueError("development corpus digest mismatch")
    names += sorted(docs.keys() - set(names))
    native = NativeBLT(Config.load(Path("blt-config.json").resolve()))
    eos = native.model.eos_id
    with args.output.open("x") as out:
        for name in names:
            if name not in gold:
                ids = native.generate([docs[name]], 128)["ids"][0]
                gold[name] = ids[: ids.index(eos) + 1] if eos in ids else ids
            print(
                json.dumps(dict(phase="native_oracle", prompt=name, ids=gold[name])),
                file=out,
                flush=True,
            )
            for cap in (128, 32):
                for width, guard in (
                    (1, "reuse"),
                    (4, "reuse"),
                    (8, "reuse"),
                    (4, "original"),
                ):
                    request = cached_request(native)
                    cls = (
                        GuardedPrefixEntropy if guard == "reuse" else IncrementalEntropy
                    )
                    request.patcher = cls(native.patcher.native)
                    selector = ReferenceSelection(native, 0.0625)
                    r = run(
                        request, docs[name], width, cap, eos_id=eos, select_ids=selector
                    )
                    exact = r["ids"] == gold[name][:cap]
                    print(
                        json.dumps(
                            dict(
                                phase="repair_screen",
                                prompt=name,
                                guard=guard,
                                margin=selector.margin,
                                width=width,
                                cap=cap,
                                checked=selector.checked,
                                changed=selector.changed,
                                exact=exact,
                                **r,
                            )
                        ),
                        file=out,
                        flush=True,
                    )
                    if not exact:
                        raise ValueError(
                            f"repair parity failed on {name} width={width} guard={guard} cap={cap}"
                        )


if __name__ == "__main__":
    main()
