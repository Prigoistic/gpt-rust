"""Single-stream inclusive CUDA event intervals for the B1 visible-first path."""
from argparse import ArgumentParser
from collections import defaultdict
from contextlib import ExitStack
import json
from pathlib import Path
import sys
from unittest.mock import patch

import torch
from blt_baseline.evidence import Config
from blt_baseline.native import NativeBLT


class Intervals:
    def __init__(self):
        self.events = defaultdict(list)
        self.phase = "target"

    def instrument(self, stack, owner, attribute, label):
        original = getattr(owner, attribute)

        def measured(*args, **kwargs):
            previous = self.phase
            if label == "draft":
                self.phase = "draft"
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            try:
                return original(*args, **kwargs)
            finally:
                end.record()
                self.events[self.phase + "/" + label].append((start, end))
                self.phase = previous

        stack.enter_context(patch.object(owner, attribute, measured))

    def totals(self):
        torch.cuda.synchronize()
        return {name: {"ms": sum(a.elapsed_time(b) for a, b in pairs), "calls": len(pairs)}
                for name, pairs in self.events.items()}


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("config", "stream", "cache", "entropy", "b1"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    sys.path[:0] = [str(path.resolve()) for path in (args.entropy, args.cache, args.stream, args.b1)]
    from global_cache import cached_request
    from probe import IncrementalEntropy
    import visible_first
    from holdout import PROMPTS as longer

    native = NativeBLT(Config.load(args.config.resolve()))
    from bytelatent.model import blt
    for group, prompts in (("short", visible_first.PROMPTS), ("longer", longer)):
        for name, prompt in prompts.items():
            gold = native.generate([prompt], 32)["ids"][0]
            for width in (1, 4):
                request = cached_request(native)
                request.patcher = IncrementalEntropy(native.patcher.native)
                intervals = Intervals()
                with ExitStack() as stack:
                    for owner, attr, label in (
                        (visible_first, "draft_logits", "draft"), (request.model, "forward", "model"),
                        (request.patcher, "patch", "entropy"), (blt, "compute_hash_embeddings", "hash"),
                        (blt, "cross_attn_mask", "cross_mask"), (request.model.global_transformer, "forward", "global"),
                        (request.model.local_encoder, "forward", "encoder"), (request.model.local_decoder, "forward", "decoder"),
                    ):
                        intervals.instrument(stack, owner, attr, label)
                    result = visible_first.run(request, prompt, width, 32)
                if result["ids"] != gold:
                    raise ValueError("profile changed greedy output")
                print("OBS " + json.dumps(dict(group=group, prompt=name, width=width,
                                                seconds=result["seconds"], stages=intervals.totals())), flush=True)


if __name__ == "__main__":
    main()
