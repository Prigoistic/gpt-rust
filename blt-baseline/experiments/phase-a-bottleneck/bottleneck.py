"""Isolate the width-eight proposal cost on frozen development prose prompts."""

import argparse
import hashlib
import json
import random
import sys
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import torch


def inputs(oracle_file):
    manifest = Path("manifest.json").read_bytes()
    if (
        hashlib.sha256(manifest).hexdigest()
        != "0387da64ede9e563865cbed1de6f41dce5a4187861fdb90f3fe493aa1f8d998e"
    ):
        raise ValueError("unexpected manifest")
    selected = {
        r["id"]: r
        for r in json.loads(manifest)
        if r["split"] == "development" and r["domain"] == "prose"
    }
    docs = {
        r["id"]: r["text"]
        for r in map(json.loads, Path("workload.jsonl").read_text().splitlines())
        if r["id"] in selected
    }
    gold = {
        r["prompt"]: r["ids"]
        for r in map(json.loads, oracle_file.read_text().splitlines())
        if r["phase"] == "native_oracle" and r["prompt"] in selected
    }
    if len(selected) != 8 or set(gold) != set(docs) or set(docs) != set(selected):
        raise ValueError("incomplete development fixtures")
    for n, t in docs.items():
        if hashlib.sha256(t.encode()).hexdigest() != selected[n]["prompt_sha256"]:
            raise ValueError("unexpected prompt")
    return docs, gold


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("development", "oracles", "output"):
        p.add_argument(key, type=Path)
    args = p.parse_args()
    docs, gold = inputs(args.oracles)
    sys.path.insert(0, str(args.development.resolve()))
    from development import Config, GuardedPrefixEntropy, NativeBLT, cached_request
    from repair import ReferenceSelection, load_runner
    from stage_profile import Intervals

    run = load_runner()
    stream = sys.modules[run.__module__]
    native = NativeBLT(Config.load(Path("blt-config.json").resolve()))
    from bytelatent.model import blt

    symbols = torch.eye(
        native.model.local_decoder.output.out_features, device=native.device
    )
    names = sorted(docs)
    random.Random(42).shuffle(names)
    with args.output.open("x") as out:
        for index, name in enumerate(names):
            tape = []
            expected_rounds = None

            def trial(mode, rep, width=8):
                nonlocal expected_rounds
                request = cached_request(native)
                request.patcher = GuardedPrefixEntropy(native.patcher.native)
                selector = ReferenceSelection(native, 0.0625)
                base_draft = stream.draft_logits
                base_decoder = request.model.local_decoder.forward
                step = 0
                inside = False
                intervals = Intervals()

                def draft(model, tokens, *rest):
                    nonlocal step, inside
                    length = tokens.shape[1]
                    inside = True
                    try:
                        if mode == "replay_draft":
                            symbol = symbols[tape[step][1]].argmax().item()
                        else:
                            symbol = base_draft(model, tokens, *rest)
                    finally:
                        inside = False
                    if mode == "capture":
                        tape.append((length, symbol))
                    elif tape[step] != (length, symbol):
                        raise ValueError("proposal trace changed")
                    step += 1
                    return symbol

                def decoder(*a, **kw):
                    if inside:
                        return symbols[tape[step][1]].view(1, 1, -1), None
                    return base_decoder(*a, **kw)

                with ExitStack() as stack:
                    if mode == "profile":
                        for owner, attr, label in [
                            (stream, "draft_logits", "draft"),
                            (request.patcher, "patch", "entropy"),
                            (request.model, "forward", "model"),
                            (native, "next_logits", "reference"),
                            (request.model.local_decoder, "forward", "decoder"),
                            (request.model.global_transformer, "forward", "global"),
                            (blt, "compute_hash_embeddings", "hash"),
                            (blt, "cross_attn_mask", "cross_mask"),
                            *[
                                (layer, "forward", "encoder_layer")
                                for layer in request.model.local_encoder.layers
                            ],
                        ]:
                            intervals.instrument(stack, owner, attr, label)
                    elif width == 8:
                        stack.enter_context(patch.object(stream, "draft_logits", draft))
                        if mode == "replay_decoder":
                            stack.enter_context(
                                patch.object(
                                    request.model.local_decoder, "forward", decoder
                                )
                            )
                    torch.cuda.synchronize()
                    start = perf_counter()
                    r = run(
                        request,
                        docs[name],
                        width,
                        128,
                        eos_id=native.model.eos_id,
                        select_ids=selector,
                    )
                    elapsed = perf_counter() - start
                rounds = [
                    (t["proposed"], t["accepted"], t["bonus"]) for t in r["rounds"]
                ]
                if mode == "capture":
                    expected_rounds = rounds
                if r["ids"] != gold[name] or (width == 8 and rounds != expected_rounds):
                    raise ValueError(
                        f"{name} {mode}: output or verification boundaries changed"
                    )
                if width == 8 and mode != "profile" and step != len(tape):
                    raise ValueError("incomplete trace")
                row = dict(
                    prompt=name,
                    input_bytes=len(docs[name].encode()),
                    mode=mode,
                    width=width,
                    rep=rep,
                    elapsed=elapsed,
                    visible_s=r["first_visible_s"],
                    rounds=rounds,
                    ids=r["ids"],
                    reference_calls=selector.checked,
                    fallbacks=request.patcher.fallback_rows,
                )
                if mode == "capture":
                    row["tape"] = tape
                if mode == "profile":
                    row["stages"] = intervals.totals()
                print(json.dumps(row), file=out, flush=True)

            trial("capture", 0)
            trial("profile", 0, 1)
            trial("profile", 0)
            arms = ["live", "replay_decoder", "replay_draft"]
            for rep in range(3):
                offset = (index + rep) % len(arms)
                for mode in arms[offset:] + arms[:offset]:
                    trial(mode, rep + 1)


if __name__ == "__main__":
    main()
