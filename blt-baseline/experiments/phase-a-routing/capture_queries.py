"""Collect one real append query per decoder layer and prose document, outside timing."""

from contextlib import ExitStack
import argparse
from functools import partial
from pathlib import Path
import sys
from unittest.mock import patch
import torch
from round_cache import RoundDecoder


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("development", "oracles", "out"):
        p.add_argument(n, type=Path)
    args = p.parse_args()
    sys.path.insert(0, str(args.development.resolve()))
    from development import Config, GuardedPrefixEntropy, NativeBLT, cached_request
    from repair import ReferenceSelection, load_runner
    from round_stream import draft_logits
    from bottleneck import inputs

    docs, gold = inputs(args.oracles)
    run = load_runner()
    native = NativeBLT(Config.load(Path("blt-config.json").resolve()))
    from bytelatent.base_transformer import apply_rotary_emb

    args.out.mkdir(exist_ok=False)
    for name in sorted(docs):
        request = cached_request(native)
        request.patcher = GuardedPrefixEntropy(native.patcher.native)
        dec = RoundDecoder(request.model.local_decoder, True)
        queries = {}

        def hook(layer_id, mod, inputs, output):
            x, rot = inputs[:2]
            cache = mod.kv_cache
            if (
                x.shape[1] != 1
                or cache.used != 131
                or layer_id in queries
                or not cache.enabled
            ):
                return
            query = mod.wq(x).view(1, 1, mod.n_heads, mod.head_dim)
            query, _ = apply_rotary_emb(query, query, 1, rot[:1])
            queries[layer_id] = dict(
                q=query[0, 0].detach().cpu(),
                k=cache.keys[0, : cache.used].transpose(0, 1).detach().cpu(),
                v=cache.values[0, : cache.used].transpose(0, 1).detach().cpu(),
            )

        with ExitStack() as s:
            for i, layer in enumerate(dec.decoder.layers):
                handle = layer.attention.register_forward_hook(partial(hook, i))
                s.callback(handle.remove)
            s.enter_context(
                patch.object(
                    sys.modules[run.__module__],
                    "draft_logits",
                    partial(draft_logits, decoder=dec),
                )
            )
            r = run(
                request,
                docs[name],
                8,
                128,
                eos_id=native.model.eos_id,
                select_ids=ReferenceSelection(native, 0.0625),
            )
        if r["ids"] != gold[name] or len(queries) != len(dec.decoder.layers):
            raise ValueError("incomplete or divergent capture: " + name)
        torch.save(queries, args.out / (name + ".pt"))


if __name__ == "__main__":
    main()
