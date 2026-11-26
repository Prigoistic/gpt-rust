"""Paired live intervention changing only the query length of the proposal decoder."""

import argparse
import json
import random
import sys
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import torch
from bottleneck import inputs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("development", "oracles", "output"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    docs, gold = inputs(a.oracles)
    sys.path.insert(0, str(a.development.resolve()))
    from development import Config, GuardedPrefixEntropy, NativeBLT, cached_request
    from repair import ReferenceSelection, load_runner
    from draft_window import draft_logits

    run = load_runner()
    stream = sys.modules[run.__module__]
    native = NativeBLT(Config.load(Path("blt-config.json").resolve()))
    methods = {"full": stream.draft_logits, "window128": draft_logits}
    names = sorted(docs)
    random.Random(42).shuffle(names)
    with a.output.open("x") as out:
        for index, n in enumerate(names):
            for rep in range(4):
                order = (
                    ("full", "window128")
                    if (rep + index) % 2 == 0
                    else ("window128", "full")
                )
                for mode in order:
                    request = cached_request(native)
                    request.patcher = GuardedPrefixEntropy(native.patcher.native)
                    selector = ReferenceSelection(native, 0.0625)
                    with patch.object(stream, "draft_logits", methods[mode]):
                        torch.cuda.synchronize()
                        start = perf_counter()
                        r = run(
                            request,
                            docs[n],
                            8,
                            128,
                            eos_id=native.model.eos_id,
                            select_ids=selector,
                        )
                        elapsed = perf_counter() - start
                    print(
                        json.dumps(
                            dict(
                                prompt=n,
                                mode=mode,
                                rep=rep,
                                elapsed=elapsed,
                                reference_calls=selector.checked,
                                fallbacks=request.patcher.fallback_rows,
                                **r,
                            )
                        ),
                        file=out,
                        flush=True,
                    )
                    if r["ids"] != gold[n]:
                        raise ValueError("output divergence: " + n)


if __name__ == "__main__":
    main()
