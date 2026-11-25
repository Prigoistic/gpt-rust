"""Matched cached greedy, width-four local, and width-four hybrid draft benchmark."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter

import torch
from blt_baseline.evidence import Config
from blt_baseline.native import NativeBLT
from suffix_draft import SuffixDraft


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "cache", "entropy", "stream", "b1", "fresh"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    sys.path[:0] = [str(path.resolve()) for path in (args.entropy, args.cache, args.stream, args.b1)]
    from global_cache import cached_request
    from probe import IncrementalEntropy
    from visible_first import PROMPTS, run
    from holdout import PROMPTS as longer

    prompts = {f"short/{k}": v for k, v in PROMPTS.items()}
    prompts.update({f"longer/{k}": v for k, v in longer.items()})
    prompts.update({f"fresh/{k}": v for k, v in json.loads(args.fresh.read_text()).items()})
    cfg = Config.load(args.config.resolve())
    native = NativeBLT(cfg)
    arms = ["greedy", "local4", "hybrid4"]
    print("OBS " + json.dumps(dict(event="setup", gpu=torch.cuda.get_device_name(), torch=torch.__version__,
        checkpoint=Path(cfg.blt_snapshot).name, upstream=cfg.upstream_revision,
        fresh_sha256=hashlib.sha256(args.fresh.read_bytes()).hexdigest())), flush=True)
    for name, prompt in prompts.items():
        gold = native.generate([prompt], 32)["ids"][0]
        for rep in range(4):
            for arm in arms[rep % 3:] + arms[:rep % 3]:
                torch.cuda.synchronize()
                start = perf_counter()
                request = cached_request(native)
                request.patcher = IncrementalEntropy(native.patcher.native)
                proposer = SuffixDraft() if arm == "hybrid4" else None
                setup = perf_counter() - start
                result = run(request, prompt, 1 if arm == "greedy" else 4, 32, block_proposer=proposer)
                elapsed = perf_counter() - start
                exact = gold == result["ids"]
                row = dict(prompt=name, arm=arm, rep=rep, elapsed=elapsed, setup_s=setup, exact=exact, **result)
                if not exact:
                    row["expected_ids"] = gold
                print("OBS " + json.dumps(row), flush=True)
                if not exact:
                    raise RuntimeError(f"reference divergence at {name} {arm}")
                del request


if __name__ == "__main__":
    main()
