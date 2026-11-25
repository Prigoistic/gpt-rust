"""Compare global KV reuse, speculative replacement and rollback with M1."""
import argparse
import json
import sys
from pathlib import Path

import torch
from blt_baseline.evidence import Config
from blt_baseline.native import NativeBLT
from global_cache import cached_request


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--b1", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.b1.resolve()))
    from fixed_width import PROMPTS, run

    native = NativeBLT(Config.load(args.config.resolve()))
    left = cached_request(native)
    right = cached_request(native)
    sequence = []
    for prompt in (PROMPTS["prose"], PROMPTS["hindi"]):
        sequence.append(torch.tensor([native.encode(prompt)], device=native.device))
    for _ in range(5):
        for index, request in enumerate((left, right)):
            tokens = sequence[index]
            ref, _ = native.next_logits(tokens)
            actual, _ = request.next_logits(tokens)
            if actual.argmax().item() != ref.argmax().item():
                raise AssertionError("interleaved requests changed the greedy byte")
            sequence[index] = torch.cat((tokens, ref.argmax(-1, keepdim=True)), dim=1)
    print("OBS " + json.dumps(dict(event="interleaved", steps_per_request=5)), flush=True)
    for name, prompt in PROMPTS.items():
        request = cached_request(native)
        cache = request.model.global_transformer
        ids = native.encode(prompt)

        reuse_observed = False

        def compare(prefix, event):
            nonlocal reuse_observed
            tokens = torch.tensor([prefix], device=native.device)
            ref, lengths = native.next_logits(tokens, diagnose=True)
            actual, other = request.next_logits(tokens, diagnose=True)
            reuse_observed |= cache.reused > 0
            values = ref.float().topk(2).values[0]
            row = dict(prompt=name, event=event, length=len(prefix), reused=cache.reused,
                       patches=cache.state.markers.size(1), patches_equal=torch.equal(lengths, other),
                       error=(ref.float()-actual.float()).abs().max().item(),
                       margin=(values[0]-values[1]).item(), ref=ref.argmax().item(),
                       actual=actual.argmax().item())
            print("OBS " + json.dumps(row), flush=True)
            if row["ref"] != row["actual"] or not row["patches_equal"] or not torch.isfinite(actual).all():
                raise AssertionError(f"divergent prefix {prefix}")
            return row["ref"]

        for step in range(17):
            next_id = compare(ids, "append")
            if step in (3, 12):
                snapshot = cache.state
                compare(ids + [88, 89, 90, 91], "tentative")
                if cache.state.markers.size(1) <= snapshot.markers.size(1):
                    raise AssertionError("fixture failed to cross a global patch boundary")
                compare(ids + [next_id], "replace")
                cache.state = snapshot
                compare(ids + [next_id], "rollback_and_replay")
            ids.append(next_id)
        compare(ids + [native.model.eos_id, 88], "document_reset")
        if not reuse_observed:
            raise AssertionError("no global patches reused")
        reference = run(native, prompt, 1, 32)
        for width in (1, 4, 8):
            result = run(cached_request(native), prompt, width, 32)
            exact = reference["ids"] == result["ids"]
            print("OBS " + json.dumps(dict(prompt=name, event="generate", width=width,
                                            exact=exact, output=result["ids"])), flush=True)
            if not exact:
                raise AssertionError(f"{name} width {width} differs from greedy")

if __name__ == "__main__":
    main()
