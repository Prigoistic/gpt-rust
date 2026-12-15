"""A6 paired benchmark. Run from the prepared Phase A replay root."""

import argparse
from contextlib import nullcontext
import gc
import json
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch

import torch
from draft_graphs import Bank, with_graphs
from round_cache import RoundDecoder, clone

ARMS = ("eager", "encoder", "both", "decoder")


def order(rep, prompt_index):
    if rep == 0:
        return ARMS
    offset = (prompt_index + rep - 1) % 4
    return ARMS[offset:] + ARMS[:offset]


def request(native, runner, prompt, steps, arm, bank, profile):
    from development import GuardedPrefixEntropy, cached_request
    from repair import ReferenceSelection
    from round_stream import draft_logits

    def region(name):
        return torch.cuda.nvtx.range(f"blt/{arm}/{name}") if profile else nullcontext()

    bank.counts.clear()
    torch.cuda.synchronize()
    start = perf_counter()
    req = cached_request(native)
    req.patcher = GuardedPrefixEntropy(native.patcher.native)
    selector = ReferenceSelection(native, 0.0625)
    decoder = RoundDecoder(req.model.local_decoder, False)
    draft_model = req.model
    if arm in ("encoder", "both"):
        draft_model = clone(
            req.model,
            local_encoder=with_graphs(req.model.local_encoder, "encoder", bank),
        )
    if arm in ("decoder", "both"):
        decoder.decoder = with_graphs(decoder.decoder, "decoder", bank)

    if profile:
        predict = decoder.predict

        def traced_predict(*args):
            with region("decoder"):
                return predict(*args)

        decoder.predict = traced_predict

    patches, proposals = [], []
    original = req.patcher.patch

    def record(*args, **kwargs):
        lengths, scores = original(*args, **kwargs)
        patches.append(lengths.clone())
        return lengths, scores

    def propose(model, *args):
        with region("draft"):
            symbol = draft_logits(draft_model, *args, decoder=decoder)
        proposals.append(symbol)
        return symbol

    stream = sys.modules[runner.__module__]
    with (
        patch.object(req.patcher, "patch", record),
        patch.object(stream, "draft_logits", propose),
    ):
        with region("request"):
            row = runner(
                req, prompt, 8, steps, eos_id=native.model.eos_id, select_ids=selector
            )
            torch.cuda.synchronize()
    elapsed = perf_counter() - start
    return dict(
        **row,
        elapsed=elapsed,
        proposals=proposals,
        patches=[p.tolist() for p in patches],
        checked=selector.checked,
        calls=dict(bank.counts),
        graph_count=len(bank.entries),
        graph_setup_s=bank.setup_s,
        graph_bytes=bank.allocated,
        reserved_bytes=torch.cuda.max_memory_reserved(),
    )


def validate(row, reference, gold):
    if row["ids"] != gold:
        raise ValueError("committed IDs differ from A100 oracle")
    if not row["patches"] or not row["proposals"]:
        raise ValueError("missing patch or proposal observations")
    for name in ("patches", "proposals"):
        if row[name] != reference[name]:
            raise ValueError(f"{name} differ from eager trace")
    for stage in ("encoder", "decoder"):
        enabled = row["arm"] in (stage, "both")
        hits = row["calls"].get(stage + "_replay", 0)
        if bool(hits) != enabled:
            raise ValueError(f"unexpected {stage} replay count {hits}")


def benchmark(docs, gold, run, out, profile=False):
    for index, name in enumerate(sorted(docs)):
        bank = Bank()
        ref = None
        for rep in range(2 if profile else 5):
            bank.warming = rep == 0
            tracing = profile and rep == 1
            with torch.cuda.profiler.profile() if tracing else nullcontext():
                for slot, arm in enumerate(order(rep, index)):
                    row = dict(
                        prompt=name,
                        rep=rep,
                        arm=arm,
                        slot=slot,
                        profile=profile,
                        **run(docs[name], arm, bank, tracing),
                    )
                    if ref is None:
                        ref = row
                    try:
                        validate(row, ref, gold[name])
                    except ValueError as error:
                        print(
                            json.dumps(dict(row, error=str(error))),
                            file=out,
                            flush=True,
                        )
                        raise
                    print(json.dumps(row), file=out, flush=True)
        del bank
        gc.collect()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("oracle", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    exp = Path("blt-baseline/experiments").resolve()
    sys.path[:0] = [str(exp / "phase-a-development"), str(exp / "phase-a-bottleneck")]
    from bottleneck import inputs
    from development import Config, NativeBLT
    from repair import load_runner

    docs, oracle = inputs(args.oracle)
    steps = 16 if args.profile or args.smoke else 128
    if steps == 16:
        docs = {"prose-long-00": docs["prose-long-00"]}
    gold = {n: oracle[n][:steps] for n in docs}
    if any(len(ids) != steps for ids in gold.values()):
        raise ValueError("incomplete A100 references")
    native = NativeBLT(Config.load(Path("blt-config.json").resolve()))
    runner = load_runner()

    def run(prompt, arm, bank, trace):
        return request(native, runner, prompt, steps, arm, bank, trace)

    with args.out.open("x") as out:
        benchmark(docs, gold, run, out, args.profile)


if __name__ == "__main__":
    main()
