"""Single-stream, draft-only CUDA graphs for the fixed-start BLT replay."""

from collections import Counter
from time import perf_counter

import torch
from torch import nn

from round_cache import clone


class Capture:
    def __init__(self, layers, h, mask, freq_cis, attn_impl):
        self.h = h.clone(memory_format=torch.contiguous_format)
        self.freqs = freq_cis.clone()
        self.mask = mask
        self.graph = torch.cuda.CUDAGraph()

        def run():
            return forward_layers(layers, self.h, self.mask, self.freqs, attn_impl)

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(4):
                run()
        stream.synchronize()
        with torch.cuda.graph(self.graph, stream=stream):
            self.output = run()

    def __call__(self, h, freqs):
        self.h.copy_(h)
        self.freqs.copy_(freqs)
        self.graph.replay()
        return self.output


def forward_layers(layers, h, mask, freqs, impl):
    for layer in layers:
        h = layer(h, mask=mask, freq_cis=freqs, attn_impl=impl)
    return h


def single_document(mask, length):
    # BLT builds xFormers local causal masks from EOS-delimited sequence lengths.
    return all(
        tuple(getattr(getattr(mask, side, None), "seqstart_py", ())) == (0, length)
        for side in ("q_seqinfo", "k_seqinfo")
    )


class Bank:
    """One model and one prompt. Freeze new captures before timed requests."""

    def __init__(self, capture=Capture, limit=256, budget=2 << 30):
        self.capture = capture
        self.limit = limit
        self.budget = budget
        self.entries = {}
        self.warming = True
        self.counts = Counter()
        self.setup_s = 0.0
        self.allocated = 0

    def apply(self, stage, layers, h, mask, freqs, impl):
        def eager():
            return forward_layers(layers, h, mask, freqs, impl)

        if (
            impl != "xformers"
            or h.size(0) != 1
            or freqs is None
            or not single_document(mask, h.size(1))
        ):
            self.counts[stage + "_fallback"] += 1
            return eager()
        key = (
            stage,
            tuple(map(id, layers)),
            h.device,
            h.shape,
            h.dtype,
            type(mask),
            getattr(mask, "_window_size", None),
            freqs.shape,
            freqs.dtype,
        )
        if key not in self.entries:
            if (
                not self.warming
                or len(self.entries) >= self.limit
                or self.allocated >= self.budget
            ):
                self.counts[stage + "_fallback"] += 1
                return eager()
            expected = eager()
            if h.is_cuda:
                torch.cuda.synchronize()
                before = torch.cuda.memory_allocated()
            start = perf_counter()
            entry = self.capture(layers, h, mask, freqs, impl)
            if not torch.equal(entry(h, freqs), expected):
                raise ValueError(f"{stage} replay mismatch at shape {h.shape}")
            self.setup_s += perf_counter() - start
            if h.is_cuda:
                self.allocated += max(0, torch.cuda.memory_allocated() - before)
                if self.allocated > self.budget:
                    raise MemoryError("graph storage exceeded the A6 allocation budget")
            self.entries[key] = entry
        self.counts[stage + "_replay"] += 1
        return self.entries[key](h, freqs)


class Stack(nn.Module):
    def __init__(self, bank, stage, layers):
        super().__init__()
        self.bank = bank
        self.stage = stage
        self.layers = nn.ModuleList(layers)

    def forward(self, h, *, mask, freq_cis, attn_impl):
        return self.bank.apply(self.stage, self.layers, h, mask, freq_cis, attn_impl)


def with_graphs(module, stage, bank):
    # Interleaved decoder cross-attention needs one graph per transformer block.
    groups = (
        [[layer] for layer in module.layers]
        if stage == "decoder" and module.cross_attn_all_layers_decoder
        else [module.layers]
    )
    return clone(
        module, layers=nn.ModuleList(Stack(bank, stage, group) for group in groups)
    )
