"""Replay the first failing development request and separate global reuse from verifier shape."""

import argparse
import json
from pathlib import Path

import torch
from development import (
    Config,
    GuardedPrefixEntropy,
    IncrementalEntropy,
    NativeBLT,
    cached_request,
    run,
)


def top(scores):
    values, indices = scores.float().topk(2)
    return dict(
        ids=indices.tolist(),
        logits=values.tolist(),
        margin=(values[0] - values[1]).item(),
    )


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", type=Path)
    args = parser.parse_args()
    rows = list(map(json.loads, args.records.read_text().splitlines()))
    failed = next(r for r in rows if r.get("exact") is False)
    name = failed["prompt"]
    gold = next(
        r["ids"] for r in rows if r["phase"] == "native_oracle" and r["prompt"] == name
    )
    offset = next(
        i for i, (actual, ref) in enumerate(zip(failed["ids"], gold)) if actual != ref
    )
    doc = next(
        r
        for r in map(json.loads, Path("workload.jsonl").read_text().splitlines())
        if r["id"] == name and r["split"] == "development"
    )
    native = NativeBLT(Config.load(Path("blt-config.json").resolve()))
    request = cached_request(native)
    cls = GuardedPrefixEntropy if failed["guard"] == "reuse" else IncrementalEntropy
    request.patcher = cls(native.patcher.native)
    prefix = native.encode(doc["text"]) + gold[:offset]
    queries = []

    def capture(_module, args, kwargs, logits):
        tokens = args[0]
        if (
            len(prefix)
            <= tokens.size(1)
            <= len(prefix) + (failed["width"] if failed["width"] > 1 else 0)
            and tokens[0, : len(prefix)].tolist() == prefix
        ):
            queries.append(
                (
                    tokens.clone(),
                    kwargs["patch_lengths"].clone(),
                    logits[0, len(prefix) - 1].clone(),
                )
            )

    handle = request.model.register_forward_hook(capture, with_kwargs=True)
    try:
        replay = run(
            request,
            doc["text"],
            failed["width"],
            failed["cap"],
            eos_id=native.model.eos_id,
        )
    finally:
        handle.remove()
    assert replay["ids"] == failed["ids"]
    short = torch.tensor([prefix], device=native.device)
    original, short_lengths = native.next_logits(short, diagnose=True)
    for tokens, lengths, cached_logits in queries:
        uncached = native.model(tokens, patch_lengths=lengths)[0, len(prefix) - 1]
        reference_lengths, _ = native.patcher.patch(tokens, include_next_token=True)
        padded_lengths, _ = native.patcher.native.patch(tokens, include_next_token=True)
        padded_short, _ = native.patcher.native.patch(short, include_next_token=True)
        probe = dict(
            prompt=name,
            offset=offset,
            cap=failed["cap"],
            width=failed["width"],
            prompt_sha256=doc["prompt_sha256"],
            gold_prefix=gold[:offset],
            expected=gold[offset],
            actual=failed["ids"][offset],
            extra_positions=tokens.size(1) - len(prefix),
            speculative_tail=tokens[0, len(prefix) :].tolist(),
            patches_match=torch.equal(lengths, reference_lengths),
            padded_patches_match=torch.equal(lengths, padded_lengths)
            and torch.equal(short_lengths, padded_short),
            cached=top(cached_logits),
            recomputed_same_shape=top(uncached),
            single_prefix=top(original[0]),
            cache_max_abs=(cached_logits.float() - uncached.float()).abs().max().item(),
            shape_max_abs=(uncached.float() - original[0].float()).abs().max().item(),
        )
        print("OBS " + json.dumps(probe), flush=True)
    if not queries:
        raise ValueError("no verifier query covered the differing byte")


if __name__ == "__main__":
    main()
