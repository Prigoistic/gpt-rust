"""Native width-eight cache decision. Run from the pinned Phase A replay root."""

import argparse
from functools import partial
import json
from pathlib import Path
import random
import sys
from time import perf_counter
from unittest.mock import patch
import torch
from round_cache import RoundDecoder


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("development", "oracles", "out"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    sys.path.insert(0, str(a.development.resolve()))
    from development import Config, GuardedPrefixEntropy, NativeBLT, cached_request
    from repair import ReferenceSelection, load_runner
    from bottleneck import inputs
    from draft_window import draft_logits as rolling
    from round_stream import draft_logits as fixed

    docs, gold = inputs(a.oracles)
    run = load_runner()
    stream = sys.modules[run.__module__]
    native = NativeBLT(Config.load(Path("blt-config.json").resolve()))
    names = sorted(docs)
    random.Random(42).shuffle(names)
    with a.out.open("x") as out:
        for index, name in enumerate(names):
            for rep in range(4):
                modes = ["rolling", "fixed", "cached"]
                order = (index + rep) % 3
                for mode in modes[order:] + modes[:order]:
                    torch.cuda.synchronize()
                    start = perf_counter()
                    req = cached_request(native)
                    req.patcher = GuardedPrefixEntropy(native.patcher.native)
                    select = ReferenceSelection(native, 0.0625)
                    method = rolling
                    if mode != "rolling":
                        decoder = RoundDecoder(
                            req.model.local_decoder, mode == "cached"
                        )
                        method = partial(fixed, decoder=decoder)
                    proposals = []

                    def record(*args):
                        symbol = method(*args)
                        proposals.append(symbol)
                        return symbol

                    with patch.object(stream, "draft_logits", record):
                        r = run(
                            req,
                            docs[name],
                            8,
                            128,
                            eos_id=native.model.eos_id,
                            select_ids=select,
                        )
                    exact = r["ids"] == gold[name]
                    print(
                        json.dumps(
                            dict(
                                prompt=name,
                                mode=mode,
                                rep=rep,
                                exact=exact,
                                proposals=proposals,
                                elapsed=perf_counter() - start,
                                checked=select.checked,
                                **r,
                            )
                        ),
                        file=out,
                        flush=True,
                    )
                    if not exact:
                        raise ValueError("held development parity gate: " + name)


if __name__ == "__main__":
    main()
