"""Single-request cache for the native BLT global transformer (inference only)."""
from copy import copy
from dataclasses import dataclass

import torch
from torch import nn


def replace_child(module, name, child):
    """Share weights but give the request its own module registration table."""
    result = copy(module)
    result._modules = module._modules.copy()
    setattr(result, name, child)
    return result


class LayerKV:
    """Adapter for the native attention module's post-RoPE KV update hook."""

    def __init__(self):
        self.prefix = None
        self.result = None

    def update(self, keys, values, positions):
        if self.prefix is not None:
            old_keys, old_values = self.prefix
            keys = torch.cat((old_keys, keys), dim=1)
            values = torch.cat((old_values, values), dim=1)
        self.result = keys, values
        return self.result


@dataclass(frozen=True)
class PatchState:
    inputs: torch.Tensor
    markers: torch.Tensor
    outputs: torch.Tensor
    layers: tuple


class GlobalPatchCache(nn.Module):
    def __init__(self, global_model):
        super().__init__()
        if global_model.training or global_model.attn_impl != "xformers":
            raise ValueError("requires the native xFormers model in evaluation mode")
        if global_model.attn_bias_type not in (None, "causal", "block_causal"):
            raise ValueError(f"unsupported global mask: {global_model.attn_bias_type}")
        self.base = global_model
        self.layers = nn.ModuleList()
        for layer in global_model.layers:
            attention = copy(layer.attention)
            if hasattr(attention, "kv_cache"):
                raise ValueError("attention already owns a cache")
            attention.kv_cache = LayerKV()
            self.layers.append(replace_child(layer, "attention", attention))
        self.state = None
        self.reused = 0

    def forward(self, *, tokens, embeds):
        from bytelatent.model.utils import create_causal_mask
        from xformers.ops.fmha.attn_bias import LowerTriangularFromBottomRightMask

        if torch.is_grad_enabled() or tokens.shape[0] != 1:
            raise ValueError("global patch cache requires a single inference request")
        base = self.base
        old = self.state
        total = tokens.size(1)
        start = 0
        # Re-evaluate the suffix from the first changed global input, including
        # shape-dependent fp16 changes in apparently closed patches.
        if old is not None:
            limit = min(total, old.markers.size(1))
            unchanged = (embeds[:, :limit] == old.inputs[:, :limit]).all(-1)
            unchanged &= tokens[:, :limit] == old.markers[:, :limit]
            start = int(unchanged.long().cumprod(1).sum().item())
        if base.attn_bias_type == "block_causal" and (tokens == base.eos_id).any().item():
            start = 0  # use native document masks for packed documents
        self.reused = start
        if start == total:
            # Discard any speculative suffix even on an exact-prefix hit.
            self.state = PatchState(embeds, tokens, old.outputs[:, :total], tuple(
                (k[:, :total], v[:, :total]) for k, v in old.layers))
            return self.state.outputs, None

        positions = torch.arange(start, total, device=tokens.device)
        frequencies = base.rope_embeddings(tok_idx=positions)
        mask = (LowerTriangularFromBottomRightMask() if start else
                create_causal_mask(total, base.attn_impl, base.attn_bias_type,
                                   tokens=tokens, eos_id=base.eos_id))
        h = embeds[:, start:]
        if base.token_embedding_projection is not None and h.shape[-1] != base.dim:
            h = base.token_embedding_projection(h)
        updated = []
        for index, layer in enumerate(self.layers):
            cache = layer.attention.kv_cache
            cache.prefix = tuple(t[:, :start] for t in old.layers[index]) if start else None
            try:
                h = layer(h, frequencies, tok_idx=positions, mask=mask, attn_impl=base.attn_impl)
                updated.append(cache.result)
            finally:
                cache.prefix = cache.result = None
        outputs = torch.cat((old.outputs[:, :start], h), dim=1) if start else h
        self.state = PatchState(embeds, tokens, outputs, tuple(updated))
        return outputs, None


def cached_request(native):
    """The existing greedy and block callers both consume this request object."""
    request = copy(native)
    cache = GlobalPatchCache(native.model.global_transformer)
    request.model = replace_child(native.model, "global_transformer", cache)
    return request
