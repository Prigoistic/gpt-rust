"""Locate repeated entropy-boundary guard triggers on an outlier and a control."""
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
    for name in ("config", "cache", "entropy", "fresh"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    sys.path[:0] = [str(p.resolve()) for p in (args.cache, args.entropy)]
    from global_cache import cached_request
    from probe import IncrementalEntropy
    native = NativeBLT(Config.load(args.config.resolve()))
    prompts = json.loads(args.fresh.read_text())
    for name in ("prose-platform", "hindi-school", "hindi-bus"):
        request = cached_request(native)
        patcher = IncrementalEntropy(native.patcher.native)
        ids = native.encode(prompts[name])
        baseline_len = len(ids)
        previous_reference = None
        for step in range(8):
            tokens = torch.tensor([ids], device=native.device)
            before = patcher.fallback_rows
            torch.cuda.synchronize()
            start = perf_counter()
            lengths, returned_scores = patcher.patch(tokens, include_next_token=True)
            torch.cuda.synchronize()
            seconds = perf_counter() - start
            scores = patcher.history[0]
            cutoff_values = scores[2:] - scores[1:-1] if patcher.monotonicity else scores[1:]
            offset = 2 if patcher.monotonicity else 1
            near = (cutoff_values - patcher.threshold).abs() <= patcher.boundary_margin_nats
            positions = (near.nonzero().flatten() + offset).tolist()
            if patcher.threshold_add is not None and not patcher.monotonicity:
                jumps = scores[2:] - scores[1:-1]
                jump_near = (jumps - patcher.threshold_add).abs() <= patcher.boundary_margin_nats
                positions.extend((jump_near.nonzero().flatten() + 2).tolist())
            change = None
            if patcher.fallback_rows > before:
                if previous_reference is not None:
                    shared = returned_scores[:, :previous_reference.size(1)]
                    change = (shared - previous_reference).abs().max().item()
                previous_reference = returned_scores.clone()
            print("OBS " + json.dumps(dict(prompt=name, step=step, prefill_tokens=baseline_len,
                fallback=patcher.fallback_rows-before, patch_s=seconds, near_indices=positions, prior_padded_scores_max_delta=change)), flush=True)
            logits = request.model(tokens, patch_lengths=lengths)
            ids.append(logits[0, -1].argmax().item())


if __name__ == "__main__":
    main()
