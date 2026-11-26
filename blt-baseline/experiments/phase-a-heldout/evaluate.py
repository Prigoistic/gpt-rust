"""Evaluate the frozen Phase A decoder against full-prefix BLT on the held-out split."""

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path
from time import perf_counter

MANIFEST_SHA = "0387da64ede9e563865cbed1de6f41dce5a4187861fdb90f3fe493aa1f8d998e"


def prompts():
    manifest = Path("manifest.json").read_bytes()
    if hashlib.sha256(manifest).hexdigest() != MANIFEST_SHA:
        raise ValueError("manifest digest mismatch")
    selected = {
        r["id"]: r["prompt_sha256"]
        for r in json.loads(manifest)
        if r["split"] == "evaluation"
    }
    docs = {}
    for r in map(json.loads, Path("workload.jsonl").read_text().splitlines()):
        name = r["id"]
        if name in selected:
            if (
                name in docs
                or hashlib.sha256(r["text"].encode()).hexdigest() != selected[name]
            ):
                raise ValueError(f"prompt digest or identity mismatch on {name}")
            docs[name] = r["text"]
    if len(selected) != 48 or set(docs) != set(selected):
        raise ValueError("incomplete held-out split")
    names = sorted(docs)
    random.Random(42).shuffle(names)
    return {n: docs[n] for n in names}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("prompts", "blt"))
    p.add_argument("out", type=Path)
    p.add_argument("--development", type=Path)
    args = p.parse_args()
    docs = prompts()
    if args.mode == "prompts":
        with args.out.open("x") as f:
            json.dump(docs, f, ensure_ascii=False)
        return
    import torch

    sys.path.insert(0, str(args.development.resolve()))
    from development import Config, GuardedPrefixEntropy, NativeBLT, cached_request
    from repair import ReferenceSelection, load_runner

    run = load_runner()
    native = NativeBLT(Config.load(Path("blt-config.json").resolve()))
    eos = native.model.eos_id
    with args.out.open("x") as f:

        def emit(**row):
            print(json.dumps(row), file=f, flush=True)

        for index, (name, prompt) in enumerate(docs.items()):
            ids = native.generate([prompt], 128)["ids"][0]
            gold = ids[: ids.index(eos) + 1] if eos in ids else ids
            emit(phase="oracle", prompt=name, ids=gold)
            for cap in (32, 128):
                for rep in range(4):
                    order = (1, 8) if (index + rep) % 2 == 0 else (8, 1)
                    for width in order:
                        torch.cuda.synchronize()
                        start = perf_counter()
                        request = cached_request(native)
                        request.patcher = GuardedPrefixEntropy(native.patcher.native)
                        selector = ReferenceSelection(native, 0.0625)
                        setup = perf_counter() - start
                        result = run(
                            request, prompt, width, cap, eos_id=eos, select_ids=selector
                        )
                        emit(
                            phase="request",
                            prompt=name,
                            cap=cap,
                            rep=rep,
                            width=width,
                            elapsed=perf_counter() - start,
                            setup_s=setup,
                            exact=result["ids"] == gold[:cap],
                            checked=selector.checked,
                            changed=selector.changed,
                            fallbacks=request.patcher.fallback_rows,
                            **result,
                        )


if __name__ == "__main__":
    main()
