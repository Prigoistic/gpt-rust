"""Exercise EOS commit behavior through the generated streaming runner on CPU."""

import importlib.util
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import torch


class EOSCommitTest(unittest.TestCase):
    def test_committed_eos_only(self):
        exp = Path(__file__).resolve().parent
        original = exp.parent / "b1-fixed-width/stream/visible_first.py"
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "visible_first.py"
            with (exp / "eos-stream.patch").open() as diff:
                subprocess.run(
                    ["patch", "-o", str(dest), str(original)],
                    stdin=diff,
                    check=True,
                    capture_output=True,
                )
            spec = importlib.util.spec_from_file_location("tested_stream", dest)
            runner = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(runner)
            ids = types.SimpleNamespace(
                decoder_patch_ids_from_lengths=lambda lengths, _, n: torch.zeros(
                    1, n, dtype=torch.long
                )
            )
            with (
                patch.dict(sys.modules, {"bytelatent.model.blt": ids}),
                patch.object(torch.cuda, "synchronize"),
                patch.object(torch.cuda, "reset_peak_memory_stats"),
                patch.object(torch.cuda, "max_memory_allocated", return_value=0),
            ):
                for gold, proposals in (
                    ([2], [2]),
                    ([69, 2], [69, 2]),
                    ([69, 70, 2], [69, 70, 2]),
                    ([69, 70, 2], [69, 70, 71]),
                    ([69, 70, 71, 2], [69, 2, 71, 2]),
                    ([69, 70, 71, 72, 73, 2], [69, 70, 71, 72, 73, 70]),
                ):
                    for width in (1, 4):
                        sequence = gold + [80] * 20

                        class Decoder(torch.nn.Module):
                            def forward(self, *, patch_embeds):
                                return patch_embeds

                        class Model(torch.nn.Module):
                            def __init__(self):
                                super().__init__()
                                self.local_decoder = Decoder()

                            def forward(self, tokens, patch_lengths):
                                self.local_decoder(patch_embeds=torch.zeros(1))
                                n = tokens.size(1)
                                logits = torch.zeros(1, n, 260)
                                logits[0, torch.arange(n), sequence[:n]] = 1
                                return logits

                        native = types.SimpleNamespace(
                            model=Model(),
                            encode=lambda _: [1],
                            device="cpu",
                            max_prefix_tokens=64,
                            patcher=types.SimpleNamespace(
                                patch=lambda *a, **kw: (torch.ones(1, 1), None)
                            ),
                        )

                        def draft(_, tokens, *args):
                            return (proposals + [80] * 20)[tokens.size(1) - 1]

                        with patch.object(runner, "draft_logits", draft):
                            result = runner.run(native, "", width, 12, eos_id=2)
                        self.assertEqual(result["ids"], gold)
                        self.assertEqual(result["raw_bytes"], len(gold) - 1)
