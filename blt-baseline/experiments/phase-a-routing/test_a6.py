"""CPU tests of graph selection, request isolation and A6 acceptance rules."""

import io
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace as NS

import pytest
import torch
from torch import nn

import a6
from draft_graphs import Bank, forward_layers, with_graphs
from summarize_a6 import analyze


class Layer(nn.Module):
    def forward(self, h, *, mask, freq_cis, attn_impl):
        return h * 2 + freq_cis


def mask(n):
    info = NS(seqstart_py=[0, n])
    return NS(k_seqinfo=info, q_seqinfo=info)


def replay(layers, h, bias, freqs, impl):
    return lambda x, f: forward_layers(layers, x, bias, f, impl)


def test_reuse_and_fallback():
    bank = Bank(capture=replay, limit=1)
    layers = [Layer()]
    h = torch.ones(1, 3, 1)

    def run(x, bias, freqs):
        return bank.apply("decoder", layers, x, bias, freqs, "xformers")

    assert torch.equal(run(h, mask(3), h), 3 * h)
    assert torch.equal(run(2 * h, mask(3), 4 * h), 8 * h)
    run(h, mask(2), h)
    run(h[:, :1], mask(1), h[:, :1])
    bank.warming = False
    bank.limit = 2
    run(h[:, :2], mask(2), h[:, :2])
    assert len(bank.entries) == 1
    assert bank.counts == {"decoder_replay": 2, "decoder_fallback": 3}


def test_bad_capture_aborts():
    bank = Bank(capture=lambda *args: lambda h, f: h)
    h = torch.ones(1, 2, 1)
    with pytest.raises(ValueError, match="replay mismatch"):
        bank.apply("decoder", [Layer()], h, mask(2), h, "xformers")
    assert not bank.entries


@pytest.mark.parametrize("interleaved", [True, False])
def test_grouping(interleaved):
    module = nn.Module()
    module.layers = nn.ModuleList([Layer(), Layer()])
    module.cross_attn_all_layers_decoder = interleaved
    wrapped = with_graphs(module, "decoder", Bank(capture=replay))
    assert len(wrapped.layers) == (2 if interleaved else 1)
    h = torch.ones(1, 3, 1)
    assert torch.equal(forward_layers(wrapped.layers, h, mask(3), h, "xformers"), 7 * h)
    assert len(module.layers) == 2 and isinstance(module.layers[0], Layer)


def test_scheduled_rows_and_decisions():
    gold = {
        f"prose-{band}-{i:02}": [42] * 128
        for band in ("long", "short")
        for i in range(4)
    }

    def run(prompt, arm, bank, tracing):
        return dict(
            ids=gold[prompt],
            raw_bytes=128,
            elapsed=1 if arm == "eager" else 0.8,
            first_visible_s=0.12 if arm == "both" else 0.1,
            proposals=[42],
            patches=[[[1]]],
            peak_bytes=10,
            graph_count=2,
            graph_setup_s=1,
            graph_bytes=3,
            calls={
                s + "_replay": 1 for s in ("encoder", "decoder") if arm in (s, "both")
            },
        )

    out = io.StringIO()
    a6.benchmark({p: p for p in gold}, gold, run, out)
    rows = list(map(json.loads, out.getvalue().splitlines()))
    report = analyze(rows, gold)
    assert (
        report["arms"]["decoder"]["advance"] and not report["arms"]["both"]["advance"]
    )
    for arm in a6.ARMS:
        assert sorted(
            row["slot"] for row in rows[:20] if row["rep"] and row["arm"] == arm
        ) == list(range(4))
    for invalid in (rows[:-1], rows + [rows[-1]]):
        with pytest.raises(ValueError, match="matrix"):
            analyze(invalid, gold)
    for field, value in (
        ("patches", [[[2]]]),
        ("proposals", [43]),
        ("ids", [43]),
        ("calls", {}),
        ("profile", True),
        ("graph_count", 3),
        ("slot", 1),
        ("graph_bytes", (2 << 30) + 1),
        ("first_visible_s", None),
    ):
        with pytest.raises(ValueError):
            analyze(rows[:-1] + [{**rows[-1], field: value}], gold)


def test_failed_request_preserved():
    out = io.StringIO()
    with pytest.raises(ValueError, match="committed"):
        a6.benchmark({"x": "doc"}, {"x": [1]}, lambda *args: dict(ids=[2]), out)
    assert json.loads(out.getvalue())["ids"] == [2]


def test_patched_stream(tmp_path, monkeypatch):
    """Run the actual three replay patches with toy layers and a rejected suffix."""
    exp = Path(__file__).resolve().parents[1]

    def apply(name, source, diff):
        target = tmp_path / name
        subprocess.run(
            ["patch", "-o", str(target), str(source)],
            input=(exp / diff).read_bytes(),
            check=True,
        )
        return target

    visible = apply(
        "visible_first.py",
        exp / "b1-fixed-width/stream/visible_first.py",
        "phase-a-hardware/eos-stream.patch",
    )
    apply("visible_repair.py", visible, "phase-a-development/reference-selection.patch")
    apply("round_stream.py", visible, "phase-a-routing/round-stream.patch")
    monkeypatch.syspath_prepend(str(tmp_path))
    for key in ("visible_repair", "round_stream"):
        monkeypatch.delitem(sys.modules, key, raising=False)
    import visible_repair

    class Decoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList([Layer(), Layer()])
            self.cross_attn_layers = nn.ModuleList()
            self.patch_embedding_projection = None
            self.cross_attn_all_layers_decoder = False
            self.eos_id = 2
            self.rope = lambda seqlen: torch.zeros(seqlen, 1)

        def forward(self, tokens, embeds, patch_embeds, **kwargs):
            n = tokens.size(1)
            output = forward_layers(
                self.layers, embeds, mask(n), self.rope(seqlen=n), "xformers"
            )
            return torch.cat((output.new_zeros(1, n, 70), output), -1), None

    class Model(nn.Module):
        eos_id = 2
        cross_attn_k = 2
        cross_attn_window_decoder = None
        cross_attn_use_flex_attention = False
        encoder_hash_tok_embedding = encoder_hash_byte_group_nb_functions = None
        encoder_hash_byte_group_size = encoder_hash_byte_group_vocab = None

        def __init__(self):
            super().__init__()
            self.local_decoder = Decoder()
            self.local_encoder = nn.Module()
            enc = self.local_encoder
            enc.layers = nn.ModuleList([Layer()])
            enc.attn_impl = "xformers"
            enc.sliding_window = 512
            enc.eos_id = 2
            enc.rope = lambda seqlen: torch.zeros(seqlen, 1)
            enc.apply_embedding = lambda tokens, embeds: embeds

        def forward(self, tokens, patch_lengths):
            self.local_decoder(
                tokens=tokens,
                embeds=tokens.unsqueeze(-1).float(),
                patch_embeds=patch_lengths,
            )
            logits = torch.zeros(1, tokens.size(1), 72)
            logits[..., 71] = 1
            return logits

    class Selector:
        checked = 0

        def __call__(self, scores, *args):
            return scores.argmax(-1).tolist()

    model = Model()
    patcher = NS(patch=lambda t, **kw: (torch.tensor([[t.size(1)]]), None))
    native = NS(
        model=model,
        patcher=NS(native=patcher),
        device="cpu",
        max_prefix_tokens=128,
        encode=lambda s: [5, 6],
    )
    modules = {
        "development": NS(
            GuardedPrefixEntropy=lambda p: p, cached_request=lambda n: NS(**vars(n))
        ),
        "repair": NS(ReferenceSelection=lambda *a: Selector()),
        "bytelatent.model.blt": NS(
            decoder_patch_ids_from_lengths=lambda lengths, start, n: torch.zeros(1, n),
            compute_hash_embeddings=lambda t, *a: t.unsqueeze(-1).float(),
            cross_attn_mask=lambda *a, **kw: None,
        ),
        "bytelatent.model.local_models": NS(
            create_causal_mask=lambda n, *a, **kw: mask(n)
        ),
        "xformers.ops.fmha.attn_bias": NS(LowerTriangularFromBottomRightMask=object),
    }
    for k, v in modules.items():
        monkeypatch.setitem(sys.modules, k, v)
    for attr in (
        "synchronize",
        "reset_peak_memory_stats",
        "max_memory_allocated",
        "max_memory_reserved",
    ):
        monkeypatch.setattr(torch.cuda, attr, lambda: 0)
    bank = Bank(capture=replay)
    for arm in a6.ARMS:
        row = a6.request(native, visible_repair.run, "x", 10, arm, bank, False)
        if arm == "eager":
            ref = row
        a6.validate(dict(row, arm=arm), ref, [71] * 10)
        assert len(row["rounds"]) == 9 and row["rounds"][0]["accepted"] == 0
        assert all(x == 70 for x in row["proposals"])
        assert isinstance(model.local_decoder.layers[0], Layer)


def test_graph_refreshes_static_inputs(monkeypatch):
    from contextlib import nullcontext
    from draft_graphs import Capture

    stream = NS(wait_stream=lambda other: None, synchronize=lambda: None)
    graph = NS()
    monkeypatch.setattr(torch.cuda, "Stream", lambda: stream)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: stream)
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: nullcontext())
    monkeypatch.setattr(torch.cuda, "CUDAGraph", lambda: graph)
    monkeypatch.setattr(torch.cuda, "graph", lambda g, stream: nullcontext())
    h = torch.ones(1, 3, 1)
    entry = Capture([Layer()], h, mask(3), h, "xformers")
    graph.replay = lambda: entry.output.copy_(entry.h * 2 + entry.freqs)
    addresses = (entry.h.data_ptr(), entry.freqs.data_ptr(), entry.output.data_ptr())
    for x, f in ((2 * h, 5 * h), (-h, h), (h, h)):
        assert torch.equal(entry(x, f), x * 2 + f)
        assert addresses == (
            entry.h.data_ptr(),
            entry.freqs.data_ptr(),
            entry.output.data_ptr(),
        )


def test_profile_requires_all_arms():
    from a6_trace import check_ranges

    ranges = {
        f"blt/{arm}/{region}": {"gpu_active_ns": 1}
        for arm in a6.ARMS
        for region in ("request", "draft", "decoder")
    }
    check_ranges(ranges)
    del ranges["blt/both/decoder"]
    with pytest.raises(ValueError, match="both/decoder"):
        check_ranges(ranges)
