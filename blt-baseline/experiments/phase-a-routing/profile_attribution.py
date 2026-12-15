"""Capture one warmed width-eight fixed-start request from the Phase A replay root."""

import argparse
from contextlib import ExitStack
from functools import partial, wraps
import json
from pathlib import Path
import sys
from unittest.mock import patch

import torch

from bottleneck import inputs
from round_cache import RoundDecoder
from round_stream import draft_logits

PROMPT = "prose-long-00"
OUTPUT_BYTES = 16


def ranged(name, function, nvtx_range):
    @wraps(function)
    def call(*args, **kwargs):
        with nvtx_range(name):
            return function(*args, **kwargs)

    return call


def run_request(native, request, runner, selector, prompt, trace=False):
    draft = partial(
        draft_logits, decoder=RoundDecoder(request.model.local_decoder, False)
    )
    stream = sys.modules[runner.__module__]
    with ExitStack() as stack:
        if trace:
            nvtx_range = torch.cuda.nvtx.range
            for owner, method, name in (
                (request.patcher, "patch", "patcher"),
                (native.patcher, "patch", "patcher"),
                (native.entropy_model, "forward", "entropy_forward"),
                (request.model, "forward", "target"),
                (native, "next_logits", "recheck"),
            ):
                stack.enter_context(
                    patch.object(
                        owner,
                        method,
                        ranged("blt/" + name, getattr(owner, method), nvtx_range),
                    )
                )
            draft = ranged("blt/draft", draft, nvtx_range)
            stack.enter_context(nvtx_range("blt/request"))
        stack.enter_context(patch.object(stream, "draft_logits", draft))
        return runner(
            request,
            prompt,
            8,
            OUTPUT_BYTES,
            eos_id=native.model.eos_id,
            select_ids=selector,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("development", "oracles", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.development.resolve()))
    from development import Config, GuardedPrefixEntropy, NativeBLT, cached_request
    from repair import ReferenceSelection, load_runner

    docs, gold = inputs(args.oracles)
    expected = gold[PROMPT][:OUTPUT_BYTES]
    if len(expected) != OUTPUT_BYTES:
        raise ValueError("attribution requires a complete A100 oracle continuation")
    native = NativeBLT(Config.load(Path("blt-config.json").resolve()))
    runner = load_runner()

    def measure(trace):
        request = cached_request(native)
        request.patcher = GuardedPrefixEntropy(native.patcher.native)
        selector = ReferenceSelection(native, 0.0625)
        return run_request(native, request, runner, selector, docs[PROMPT], trace)

    if measure(False)["ids"] != expected:
        raise ValueError("warmup diverged from the A100 oracle")
    with args.out.open("x") as out:
        with torch.cuda.profiler.profile():
            row = measure(True)
        exact = row["ids"] == expected
        json.dump({"prompt": PROMPT, "expected": expected, "exact": exact, **row}, out)
    if not exact:
        raise ValueError("profiled request diverged from the A100 oracle")


if __name__ == "__main__":
    main()
