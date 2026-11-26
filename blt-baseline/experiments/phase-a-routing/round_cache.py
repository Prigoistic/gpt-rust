"""Request-private local decoder for a fixed-anchor, single-sequence draft round."""

from copy import copy
import torch
from torch import nn


def clone(module, **children):
    result = copy(module)
    result._modules = {**module._modules, **children}
    return result


class Once(nn.Module):
    def __init__(self, module):
        super().__init__()
        self.module = module
        self.value = None

    def forward(self, x):
        if self.value is None:
            self.value = self.module(x)
        return self.value


class PositionedRope(nn.Module):
    def __init__(self, rope):
        super().__init__()
        self.rope = rope
        self.offset = 0

    def forward(self, seqlen):
        return self.rope(seqlen=self.offset + seqlen)[self.offset :]


class LayerKV:
    def __init__(self, capacity):
        self.capacity = capacity
        self.keys = self.values = None
        self.used = 0
        self.enabled = True

    def update(self, keys, values, positions):
        if not self.enabled:
            return keys, values
        end = self.used + keys.size(1)
        if end > self.capacity or keys.shape != values.shape or keys.size(0) != 1:
            raise ValueError("invalid draft KV append")
        if self.keys is None:
            shape = (1, self.capacity, *keys.shape[2:])
            self.keys = keys.new_empty(shape)
            self.values = values.new_empty(shape)
        self.keys[:, self.used : end].copy_(keys)
        self.values[:, self.used : end].copy_(values)
        self.used = end
        return self.keys[:, :end], self.values[:, :end]


class RoundDecoder:
    def __init__(self, source, incremental):
        self.incremental = incremental
        self.caches = []
        self.fixed = []

        def memo(module):
            m = Once(module)
            self.fixed.append(m)
            return m

        cross = nn.ModuleList(
            clone(
                m,
                cross_attn_norm_kv=memo(m.cross_attn_norm_kv),
                wk=memo(m.wk),
                wv=memo(m.wv),
            )
            for m in source.cross_attn_layers
        )
        children = dict(cross_attn_layers=cross, rope=PositionedRope(source.rope))
        if source.patch_embedding_projection is not None:
            children["patch_embedding_projection"] = memo(
                source.patch_embedding_projection
            )
        if incremental:
            layers = []
            for m in source.layers:
                a = copy(m.attention)
                if hasattr(a, "kv_cache"):
                    raise ValueError("source unexpectedly contains a KV cache")
                a.kv_cache = LayerKV(135)
                self.caches.append(a.kv_cache)
                layers.append(clone(m, attention=a))
            children["layers"] = nn.ModuleList(layers)
        self.decoder = clone(source, **children)
        self.anchor = None
        self.frozen = None
        self.length = 0

    def predict(self, model, tokens, h, lengths, frozen, anchor):
        from bytelatent.model.blt import cross_attn_mask
        from xformers.ops.fmha.attn_bias import LowerTriangularFromBottomRightMask

        length = tokens.size(1)
        fresh = anchor is not self.anchor or frozen is not self.frozen
        if fresh:
            self.anchor, self.frozen = anchor, frozen
            self.left = max(0, length - 128)
            self.first_length = length
            self.has_eos = (tokens[:, self.left :] == self.decoder.eos_id).any().item()
            for cache in self.caches:
                cache.used = 0
            for m in self.fixed:
                m.value = None
        elif length != self.length + 1 or length - self.first_length >= 8:
            raise ValueError("unexpected proposal position")
        self.length = length
        active = self.incremental and not self.has_eos
        for cache in self.caches:
            cache.enabled = active
        one = active and not fresh
        start = length - 1 if one else self.left
        self.decoder.rope.offset = start - self.left
        old = anchor.size(1)
        if start >= old:
            ids = anchor[:, -1:].expand(-1, length - start)
        else:
            ids = torch.cat(
                (anchor[:, start:], anchor[:, -1:].expand(-1, length - old)), dim=1
            )
        cross_mask = cross_attn_mask(
            ids,
            lengths,
            length - start,
            cross_attn_k=model.cross_attn_k,
            window=model.cross_attn_window_decoder,
            block_mask=model.cross_attn_use_flex_attention,
        )
        # With one query and no internal EOS all earlier KV entries in this
        # <=135-position round are inside the checkpoint's 512-position window.
        mask = LowerTriangularFromBottomRightMask() if one else None
        scores, _ = self.decoder(
            tokens=tokens[:, start:],
            embeds=h[:, start:],
            patch_embeds=frozen,
            cross_mask=cross_mask,
            mask=mask,
        )
        symbol = scores[0, -1].argmax().item()
        self.has_eos |= symbol == self.decoder.eos_id
        return symbol
