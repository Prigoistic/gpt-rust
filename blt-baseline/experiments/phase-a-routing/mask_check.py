"""Exercise the pinned upstream cross-attention mask without a CUDA installation."""

import argparse
import ast
import hashlib
import json
from pathlib import Path
import torch

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("config", type=Path)
    p.add_argument("upstream", type=Path)
    a = p.parse_args()
    source = a.upstream / "bytelatent/model/blt.py"
    config = json.loads(a.config.read_bytes())["args"]
    tree = ast.parse(source.read_text())
    fn = next(
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "create_patch_mask_from_ids"
    )
    namespace = {"torch": torch}
    exec(
        compile(ast.Module(body=[fn], type_ignores=[]), str(source), "exec"), namespace
    )
    ids = torch.arange(17).reshape(1, -1)
    mask = namespace[fn.name](ids, 17, window=config["cross_attn_window_decoder"])
    expanded = mask.repeat_interleave(config["cross_attn_k"], dim=-1)
    expected = ids[:, :, None] == (torch.arange(34) // 2)
    if not torch.equal(expanded, expected):
        raise ValueError("mask differs from one patch with two subkeys")
    print(
        json.dumps(
            dict(
                checkpoint_config_sha256=hashlib.sha256(
                    a.config.read_bytes()
                ).hexdigest(),
                upstream_model_file_sha256=hashlib.sha256(
                    source.read_bytes()
                ).hexdigest(),
                query_patch_ids=ids.numel(),
                cross_keys_per_query=expanded.sum(-1).unique().tolist(),
                self_attention_window=config["local_attention_window_len"],
            ),
            indent=2,
        )
    )
