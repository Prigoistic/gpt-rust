"""Compare dense, recent-only and ideal mass-ranked block reads for single queries."""

import argparse
import json
import math
from pathlib import Path
from statistics import median
import torch
import torch.nn.functional as F


def ideal_indices(q, k, budget=64, block=16):
    # q [head,dim], k [head,seq,dim]. Pin the newest block, group backward
    # from it. Exclude the incomplete oldest block from both sparse candidates.
    heads, size, dim = k.shape
    if budget % block or not block <= budget <= size:
        raise ValueError("budget must fit in full blocks")
    first = size % block
    scores = torch.einsum("hd,hsd->hs", q.float(), k.float()) / math.sqrt(dim)
    mass = scores.softmax(-1)[:, first:].reshape(heads, -1, block).sum(-1)
    older = mass[:, :-1].topk(budget // block - 1).indices
    last = older.new_full((heads, 1), mass.size(1) - 1)
    blocks = torch.cat((older, last), dim=-1).sort().values
    return (
        first + blocks[:, :, None] * block + torch.arange(block, device=k.device)
    ).reshape(heads, budget)


def read(q, k, v, indices=None):
    if indices is not None:
        index = indices[:, :, None].expand(-1, -1, k.size(-1))
        k = k.gather(1, index)
        v = v.gather(1, index)
    return F.scaled_dot_product_attention(q[None, :, None, :], k[None], v[None])[
        0, :, 0
    ]


def controls():
    torch.manual_seed(42)
    heads, length, dim = 16, 135, 64
    q = torch.randn(heads, dim, dtype=torch.float64)
    k = torch.randn(heads, length, dim, dtype=torch.float64)
    v = torch.randn_like(k)
    rows = []
    for scene in ("flat", "old_signal", "recent_signal"):
        keys = k.clone()
        if scene == "flat":
            keys.zero_()
        else:
            start = length % 16 + 16 if scene == "old_signal" else length - 32
            keys[:, start : start + 16] += q[:, None, :] * 1.5
        p = (torch.einsum("hd,hsd->hs", q, keys) / math.sqrt(dim)).softmax(-1)
        dense = read(q, keys, v)
        for budget in (32, 64):
            recent = torch.arange(length - budget, length).expand(heads, -1)
            ideal = ideal_indices(q, keys, budget)
            for label, ix in (("recent", recent), ("ideal", ideal)):
                rows.append(
                    dict(
                        scene=scene,
                        mode=label,
                        budget=budget,
                        mass=p.gather(1, ix).sum(-1).mean().item(),
                        relative_error=(
                            (dense - read(q, keys, v, ix)).norm() / dense.norm()
                        ).item(),
                    )
                )
    return rows


def gpu_probe(directory):
    names = {f"prose-{b}-{i:02}" for b in ("short", "long") for i in range(4)}
    paths = sorted(directory.glob("*.pt"))
    if {p.stem for p in paths} != names:
        raise ValueError("missing query captures")
    rows = []
    for path in paths:
        layers = torch.load(path, map_location="cuda", weights_only=True)
        if set(layers) != set(range(9)):
            raise ValueError("missing layers")
        for layer, tensors in sorted(layers.items()):
            q, k, v = (tensors[n] for n in ("q", "k", "v"))
            dense = read(q, k, v)
            probs = (
                torch.einsum("hd,hsd->hs", q.float(), k.float()) / math.sqrt(q.size(-1))
            ).softmax(-1)
            for budget in (32, 64):
                ideal = ideal_indices(q, k, budget)
                methods = {
                    "dense": lambda: read(q, k, v),
                    "recent": lambda: read(q, k[:, -budget:], v[:, -budget:]),
                    "ideal": lambda: read(q, k, v, ideal),
                }
                readings = {m: [] for m in methods}
                for rep in range(4):
                    order = list(methods)
                    order = order[rep % 3 :] + order[: rep % 3]
                    for mode in order:
                        start, end = (
                            torch.cuda.Event(enable_timing=True) for _ in range(2)
                        )
                        start.record()
                        for _ in range(20):
                            methods[mode]()
                        end.record()
                        end.synchronize()
                        if rep:
                            readings[mode].append(start.elapsed_time(end) / 20)
                for mode, method in methods.items():
                    mass = (
                        1.0
                        if mode == "dense"
                        else (
                            probs[:, -budget:]
                            if mode == "recent"
                            else probs.gather(1, ideal)
                        )
                        .sum(-1)
                        .mean()
                        .item()
                    )
                    rows.append(
                        dict(
                            prompt=path.stem,
                            layer=layer,
                            budget=budget,
                            mode=mode,
                            ms=median(readings[mode]),
                            mass=mass,
                            relative_error=(
                                (dense.float() - method().float()).norm()
                                / dense.float().norm().clamp_min(1e-12)
                            ).item(),
                        )
                    )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--captures", type=Path)
    args = parser.parse_args()
    print(
        json.dumps(gpu_probe(args.captures) if args.captures else controls(), indent=2)
    )
