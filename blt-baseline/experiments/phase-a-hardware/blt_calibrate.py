"""Time six unsealed cells and check each verified policy against cached greedy."""

import argparse
import hashlib
import json
import sys
from pathlib import Path
from time import perf_counter

import torch
from blt_baseline.evidence import Config
from blt_baseline.native import NativeBLT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "experiments", "workload", "stream", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    sys.path[:0] = [str(args.stream.resolve())] + [
        str((args.experiments / d).resolve())
        for d in ("incremental-cache", "global-patch-cache", "verified-suffix-drafting")
    ]
    from global_cache import cached_request
    from guarded_prefix import GuardedPrefixEntropy
    from visible_first import run

    cfg = Config.load(args.config.resolve())
    native = NativeBLT(cfg)
    rows = [json.loads(line) for line in args.workload.read_text().splitlines()]
    selected = [
        r for r in rows if r["split"] == "development" and r["id"].endswith("-00")
    ]
    assert len(selected) == 6
    with args.out.open("x") as f:
        for row in selected:
            prompt = row["text"]
            assert hashlib.sha256(prompt.encode()).hexdigest() == row["prompt_sha256"]
            prior = {}
            for cap in (32, 128):
                gold = None
                for width in (1, 4, 8):
                    torch.cuda.synchronize()
                    start = perf_counter()
                    request = cached_request(native)
                    request.patcher = GuardedPrefixEntropy(native.patcher.native)
                    setup = perf_counter() - start
                    r = run(request, prompt, width, cap, eos_id=native.model.eos_id)
                    ids = r["ids"]
                    if gold is None:
                        gold = ids
                    older = prior.get(width, [])
                    exact = ids == gold and ids[: len(older)] == older
                    if (
                        native.model.eos_id in ids
                        and ids.index(native.model.eos_id) != len(ids) - 1
                    ):
                        raise AssertionError("committed after EOS")
                    prior[width] = ids
                    obs = dict(
                        prompt=row["id"],
                        input_bytes=row["input_bytes"],
                        cap=cap,
                        width=width,
                        exact=exact,
                        stop="eos" if ids[-1] == native.model.eos_id else "length",
                        setup_s=setup,
                        elapsed=perf_counter() - start,
                        fallbacks=request.patcher.fallback_rows,
                        **r,
                    )
                    print(json.dumps(obs), file=f, flush=True)
                    if not exact:
                        raise ValueError(
                            f"calibration divergence: {row['id']} {cap} {width}"
                        )


if __name__ == "__main__":
    main()
