"""Small paired T4 control using the existing visible-first B1 generator."""
import argparse
import json
import sys
from copy import copy
from pathlib import Path
from time import perf_counter

import torch
from blt_baseline.evidence import Config
from blt_baseline.native import NativeBLT
from global_cache import cached_request


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--stream", required=True, type=Path)
    parser.add_argument("--entropy-probe", required=True, type=Path)
    parser.add_argument("--longer-prompts", type=Path, metavar="B1_DIRECTORY")
    args = parser.parse_args()
    sys.path[:0] = [str(args.entropy_probe.resolve()), str(args.stream.resolve())]
    from probe import IncrementalEntropy
    from visible_first import PROMPTS, run

    prompts = PROMPTS
    if args.longer_prompts:
        sys.path.insert(0, str(args.longer_prompts.resolve()))
        from holdout import PROMPTS as longer_prompts
        prompts = longer_prompts

    cfg = Config.load(args.config.resolve())
    native = NativeBLT(cfg)
    print("OBS " + json.dumps(dict(event="setup", torch=torch.__version__,
                                    gpu=torch.cuda.get_device_name(), upstream=cfg.upstream_revision,
                                    main=Path(cfg.blt_snapshot).name, entropy=Path(cfg.entropy_snapshot).name)))
    arms = (("entropy_only", 1), ("global", 1), ("global", 4), ("global", 8))
    for name, prompt in prompts.items():
        gold = native.generate([prompt], 32)["ids"][0]
        for rep in range(4):
            for mode, width in arms[rep:] + arms[:rep]:
                torch.cuda.synchronize()
                start = perf_counter()
                request = cached_request(native) if mode == "global" else copy(native)
                request.patcher = IncrementalEntropy(native.patcher.native)
                setup = perf_counter() - start
                result = run(request, prompt, width, 32)
                exact = result["ids"] == gold
                row = dict(prompt=name, mode=mode, width=width, rep=rep, exact=exact,
                           setup_s=setup, **result)
                if not exact:
                    row["expected_ids"] = gold
                print("OBS " + json.dumps(row), flush=True)
                if not exact:
                    raise AssertionError(f"{name} {mode} {width} changed output")
                del request


if __name__ == "__main__":
    main()
