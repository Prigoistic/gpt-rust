import unittest
import sys
from types import SimpleNamespace
from unittest.mock import patch
import torch
from round_cache import LayerKV, PositionedRope, RoundDecoder
from sparse_probe import controls, ideal_indices, read


class Mechanisms(unittest.TestCase):
    def test_cache_append_reset_and_position(self):
        torch.manual_seed(7)
        keys, values = torch.randn(2, 1, 135, 2, 8, dtype=torch.float64)
        q = torch.randn(2, 8, dtype=torch.float64)
        cache = LayerKV(135)
        for offset, count in [(0, 128)] + [(i, 1) for i in range(128, 135)]:
            k, v = cache.update(
                keys[:, offset : offset + count],
                values[:, offset : offset + count],
                None,
            )
            end = offset + count
            actual = read(q, k[0].transpose(0, 1), v[0].transpose(0, 1))
            expected = read(
                q, keys[0, :end].transpose(0, 1), values[0, :end].transpose(0, 1)
            )
            torch.testing.assert_close(actual, expected)
        with self.assertRaises(ValueError):
            cache.update(keys[:, :1], values[:, :1], None)
        cache.used = 0
        k, v = cache.update(-keys[:, :2], -values[:, :2], None)
        torch.testing.assert_close(k, -keys[:, :2])
        self.assertEqual(v.size(1), 2)

        class Rope(torch.nn.Module):
            def forward(self, seqlen):
                return torch.arange(seqlen)

        rope = PositionedRope(Rope())
        rope.offset = 128
        self.assertEqual(rope(1).tolist(), [128])

    def test_two_rounds_with_rejected_suffix(self):
        # Tiny causal decoder exercises the same request-private hook and offset.
        nn = torch.nn

        class Rope(nn.Module):
            def forward(self, seqlen):
                return torch.arange(seqlen).double()

        class Decoder(nn.Module):
            def __init__(self):
                super().__init__()
                self.layers = nn.ModuleList([nn.Module()])
                self.layers[0].attention = nn.Identity()
                self.cross_attn_layers = nn.ModuleList([])
                self.patch_embedding_projection = nn.Identity()
                self.rope = Rope()
                self.eos_id = 255

            def forward(self, tokens, embeds, patch_embeds, cross_mask, mask):
                x = (
                    embeds
                    + self.rope(tokens.size(1))[None, :, None].sin()
                    + self.patch_embedding_projection(patch_embeds)[:, 0:1]
                )
                a = self.layers[0].attention
                k = v = x.unsqueeze(2)
                if hasattr(a, "kv_cache"):
                    k, v = a.kv_cache.update(k, v, None)
                q = x.unsqueeze(1)
                logits = torch.nn.functional.scaled_dot_product_attention(
                    q, k.transpose(1, 2), v.transpose(1, 2), is_causal=mask is None
                )
                self.observed = logits[0, 0, -1].clone()
                return logits[:, 0], None

        torch.manual_seed(42)
        source = Decoder()
        fixed = RoundDecoder(source, False)
        cached = RoundDecoder(source, True)
        model = SimpleNamespace(
            cross_attn_k=2,
            cross_attn_window_decoder=None,
            cross_attn_use_flex_attention=True,
        )
        modules = {
            "bytelatent.model.blt": SimpleNamespace(
                cross_attn_mask=lambda *a, **k: None
            ),
            "xformers.ops.fmha.attn_bias": SimpleNamespace(
                LowerTriangularFromBottomRightMask=object
            ),
        }
        with patch.dict(sys.modules, modules), torch.inference_mode():
            for begin, count in ((145, 8), (148, 4)):
                # The new anchor starts inside the previous speculative suffix.
                h = torch.randn(1, begin + count, 8, dtype=torch.float64)
                tokens = torch.zeros(1, begin + count, dtype=torch.long)
                anchor = torch.zeros(1, begin - 1, dtype=torch.long)
                frozen = torch.randn(1, 1, 8, dtype=torch.float64)
                for n in range(begin, begin + count):
                    args = (model, tokens[:, :n], h[:, :n], None, frozen, anchor)
                    self.assertEqual(fixed.predict(*args), cached.predict(*args))
                    torch.testing.assert_close(
                        fixed.decoder.observed, cached.decoder.observed
                    )
        self.assertFalse(hasattr(source.layers[0].attention, "kv_cache"))

    def test_sparse_gather_and_controls(self):
        torch.manual_seed(12)
        q = torch.randn(2, 8)
        k, v = torch.randn(2, 2, 128, 8)
        ix = ideal_indices(q, k, 128)
        torch.testing.assert_close(read(q, k, v, ix), read(q, k, v))
        lookup = {(r["scene"], r["mode"], r["budget"]): r["mass"] for r in controls()}
        self.assertAlmostEqual(lookup["flat", "ideal", 64], 64 / 135)
        self.assertGreater(lookup["old_signal", "ideal", 64], 0.99)
        self.assertLess(lookup["old_signal", "recent", 64], 0.01)


if __name__ == "__main__":
    unittest.main()
