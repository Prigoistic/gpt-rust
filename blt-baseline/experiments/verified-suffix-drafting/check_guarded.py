"""Boundary oracle probes and interleaved width-four timing for prefix-score reuse."""
from argparse import ArgumentParser
import json
from pathlib import Path
import sys
from time import perf_counter

import torch
from blt_baseline.evidence import Config
from blt_baseline.native import NativeBLT


@torch.inference_mode()
def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("config", "cache", "entropy", "stream", "fresh"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    sys.path[:0] = [str(p.resolve()) for p in (args.entropy, args.cache, args.stream)]
    from global_cache import cached_request
    from probe import IncrementalEntropy
    from guarded_prefix import GuardedPrefixEntropy
    from visible_first import run
    native = NativeBLT(Config.load(args.config.resolve()))
    underlying = native.patcher.native
    prompts = json.loads(args.fresh.read_text())
    for name in ("prose-platform", "hindi-school", "hindi-bus"):
        prompt = prompts[name]
        ids = torch.tensor([native.encode(prompt)], device=native.device)
        probe = GuardedPrefixEntropy(underlying)

        def check(tokens, event, cutoff=None):
            before = probe.fallback_rows
            reuses = probe.reuses
            observed, scores = probe.patch(tokens, include_next_token=True, threshold=cutoff)
            reference, padded = underlying.patch(tokens, include_next_token=True, threshold=cutoff)
            if not torch.equal(observed, reference):
                raise AssertionError(f"{name} {event} changed patch boundaries")
            print("OBS " + json.dumps(dict(prompt=name, event=event, exact=True,
                fallback=probe.fallback_rows-before, reuse=probe.reuses-reuses,
                max_score_error=(scores-padded).abs().max().item())), flush=True)

        suffix = torch.tensor([[90, 91, 92, 93]], device=native.device)
        check(ids, "prefill")
        extended = torch.cat((ids, suffix), 1)
        check(extended, "draft")
        check(torch.cat((ids, suffix[:, :2], suffix[:, :1]), 1), "correct")
        raw = probe.scores(extended)
        last = raw[0, -1] - raw[0, -2] if underlying.monotonicity else raw[0, -1]
        check(extended, "ambiguous_suffix", last.item())
        if probe.fallback_rows == 0:
            raise AssertionError("forced boundary did not run a padded reference")
        check(ids[:, :-3], "truncate")
        check(torch.cat((ids, torch.full_like(suffix[:, :1], underlying.entropy_model.eos_id), suffix), 1), "eos")
        probe.reset()
        if probe.reference is not None:
            raise AssertionError("reset retained padded state")
        check(ids, "reset")
        gold = native.generate([prompt], 32)["ids"][0]
        for rep in range(4):
            policies = (IncrementalEntropy, GuardedPrefixEntropy)
            for cls in policies[::(-1 if rep % 2 else 1)]:
                torch.cuda.synchronize()
                start = perf_counter()
                request = cached_request(native)
                request.patcher = cls(underlying)
                setup = perf_counter() - start
                result = run(request, prompt, 4, 32)
                elapsed = perf_counter() - start
                if result["ids"] != gold:
                    raise AssertionError(f"{name} {cls.__name__} failed greedy parity")
                print("OBS " + json.dumps(dict(prompt=name, event="timing", policy=cls.__name__, rep=rep,
                      seconds=elapsed, first_visible_s=result["first_visible_s"]+setup, ids=result["ids"],
                      fallbacks=request.patcher.fallback_rows, reuses=getattr(request.patcher, "reuses", 0))),
                      flush=True)


if __name__ == "__main__":
    main()
