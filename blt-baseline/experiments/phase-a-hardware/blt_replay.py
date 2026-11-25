"""Replay native padded greedy and guarded cached width four on the same T4 corpus."""

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from time import perf_counter

import torch
from blt_baseline.evidence import Config
from blt_baseline.native import NativeBLT


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "experiments", "prompts", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    exp = args.experiments
    sys.path[:0] = [
        str((exp / path).resolve())
        for path in (
            "incremental-cache",
            "global-patch-cache",
            "verified-suffix-drafting",
            "b1-fixed-width/stream",
        )
    ]
    from global_cache import cached_request
    from guarded_prefix import GuardedPrefixEntropy
    from visible_first import run

    rows = [
        json.loads(line)
        for line in (exp / "verified-suffix-drafting/requests.jsonl")
        .read_text()
        .splitlines()
    ]
    digest = hashlib.sha256(args.prompts.read_bytes()).hexdigest()
    assert digest == rows[0]["fresh_sha256"]
    old = {
        r["prompt"].split("/", 1)[1]: r["ids"]
        for r in rows
        if r.get("arm") == "greedy"
        and r["rep"] == 0
        and r["prompt"].startswith("fresh/")
    }
    cfg = Config.load(args.config.resolve())
    native = NativeBLT(cfg)
    padded = native.patcher.native
    native.patcher = padded
    with args.out.open("x") as out:

        def emit(**r):
            print(json.dumps(r, ensure_ascii=False), file=out, flush=True)

        emit(
            event="setup",
            torch=torch.__version__,
            cuda=torch.version.cuda,
            gpu=torch.cuda.get_device_name(),
            prompt_sha256=digest,
            source=cfg.upstream_revision,
            checkpoint=Path(cfg.blt_snapshot).name,
            entropy_checkpoint=Path(cfg.entropy_snapshot).name,
            environment=sys.prefix,
            torch_file=torch.__file__,
        )
        for name, prompt in json.loads(args.prompts.read_text()).items():
            ids = native.encode(prompt)
            hist = Counter()
            guard = GuardedPrefixEntropy(padded)
            for suffix in ([], [88, 89, 90, 91], [88, 92], [native.model.eos_id, 90]):
                tokens = torch.tensor([ids + suffix], device=native.device)
                ref, _ = padded.patch(tokens, include_next_token=True)
                opt, _ = guard.patch(tokens, include_next_token=True)
                if not torch.equal(ref, opt):
                    raise ValueError(f"patch divergence: {name} {suffix}")
                if not suffix:
                    hist.update(v for v in ref.flatten().tolist() if v > 0)
            emit(
                event="patch_check",
                prompt=name,
                matched=4,
                prefill_patch_histogram=hist,
            )
            torch.cuda.synchronize()
            start = perf_counter()
            ref = native.generate([prompt], 32)
            torch.cuda.synchronize()
            elapsed = perf_counter() - start
            gold = ref["ids"][0]
            emit(
                event="padded",
                prompt=name,
                seconds=elapsed,
                ids=gold,
                same_as_archive=gold == old[name],
            )
            if gold != old[name]:
                raise ValueError(f"padded greedy differs from stored M1: {name}")
            for rep in range(4):
                torch.cuda.synchronize()
                start = perf_counter()
                request = cached_request(native)
                request.patcher = GuardedPrefixEntropy(padded)
                setup = perf_counter() - start
                result = run(request, prompt, 4, 32)
                elapsed = perf_counter() - start
                emit(
                    event="cached",
                    prompt=name,
                    rep=rep,
                    seconds=elapsed,
                    ids=result["ids"],
                    input_bytes=len(prompt.encode()),
                    output_bytes=result["raw_bytes"],
                    first_visible_s=result["first_visible_s"] + setup
                    if result["first_visible_s"] is not None
                    else None,
                    first_byte_s=result["first_byte_s"] + setup
                    if result["first_byte_s"] is not None
                    else None,
                    peak_bytes=result["peak_bytes"],
                    fallbacks=request.patcher.fallback_rows,
                    reuses=request.patcher.reuses,
                    exact=result["ids"] == gold,
                )
                if result["ids"] != gold:
                    raise ValueError(
                        f"cached greedy differs from padded reference: {name}"
                    )


if __name__ == "__main__":
    main()
