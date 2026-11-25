"""Score an identical source continuation with native BLT or pinned Qwen/vLLM."""

import argparse
import hashlib
import json
import math
import re
from pathlib import Path

from workload import documents, digest


def prepare(manifest, weights):
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(weights / "tokenizer.json"))
    rows = [
        r for r in manifest if r["split"] == "development" and r["id"].endswith("-00")
    ]
    for domain in ("prose", "python", "hindi"):
        wanted = {r["source_id"]: r for r in rows if r["domain"] == domain}
        for source, _, text, _ in documents(domain):
            if source not in wanted:
                continue
            r = wanted.pop(source)
            raw = text.encode()
            assert digest(raw) == r["document_sha256"]
            begin = r["byte_offset"]
            prompt_bytes = raw[begin : begin + r["input_bytes"]]
            assert digest(prompt_bytes) == r["prompt_sha256"]
            prompt = prompt_bytes.decode()
            # A separator belongs to the suffix. Verify BPE prefix stability separately.
            starts = [m.start() for m in re.finditer(r"\s+", prompt) if m.start() > 0]
            if not starts:
                raise ValueError(r["id"] + " has no whitespace boundary")
            for start in reversed(starts):
                prefix = prompt[:start]
                cut = begin + len(prefix.encode())
                target = raw[cut : cut + 48].decode(errors="ignore")
                prefix_ids = tokenizer.encode(prefix, add_special_tokens=False).ids
                joint = tokenizer.encode(prefix + target, add_special_tokens=False).ids
                if (
                    joint[: len(prefix_ids)] == prefix_ids
                    and tokenizer.decode(joint) == prefix + target
                ):
                    break
            else:
                raise ValueError("no stable BPE boundary: " + r["id"])
            yield dict(
                id=r["id"],
                prefix=prefix,
                target=target,
                target_bytes=len(target.encode()),
                target_sha256=digest(target.encode()),
            )
            if not wanted:
                break
        if wanted:
            raise ValueError("source document missing")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "qwen", "blt"))
    parser.add_argument("--fixtures", required=True, type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--config", type=Path)
    args = parser.parse_args()
    if args.action == "prepare":
        samples = list(prepare(json.loads(args.manifest.read_text()), args.weights))
        assert len(samples) == 6
        with args.fixtures.open("x") as f:
            json.dump(samples, f, ensure_ascii=False)
        return
    samples = json.loads(args.fixtures.read_text())
    if args.action == "qwen":
        from vllm import LLM, SamplingParams

        model = LLM(
            model=str(args.weights),
            dtype="half",
            max_model_len=4096,
            max_num_seqs=8,
            max_num_batched_tokens=4096,
            gpu_memory_utilization=0.85,
            seed=42,
        )
        tokenizer = model.get_tokenizer()
        for s in samples:
            prefix = tokenizer.encode(s["prefix"], add_special_tokens=False)
            joint = tokenizer.encode(
                s["prefix"] + s["target"], add_special_tokens=False
            )
            if (
                joint[: len(prefix)] != prefix
                or tokenizer.decode(joint, clean_up_tokenization_spaces=False)
                != s["prefix"] + s["target"]
            ):
                raise ValueError("BPE boundary or roundtrip mismatch: " + s["id"])
            output = model.generate(
                [{"prompt_token_ids": joint}],
                SamplingParams(temperature=0, max_tokens=1, prompt_logprobs=1),
                use_tqdm=False,
            )[0]
            nll = -sum(
                output.prompt_logprobs[i][joint[i]].logprob
                for i in range(len(prefix), len(joint))
            )
            emit(s, nll, len(joint) - len(prefix))
    else:
        from blt_baseline.evidence import Config
        from blt_baseline.native import NativeBLT

        native = NativeBLT(Config.load(args.config.resolve()))
        native.patcher = native.patcher.native
        for s in samples:
            scores = native.score(s["prefix"], s["target"])
            assert scores["scored_bytes"] == s["target_bytes"]
            emit(s, scores["nll_nats"], s["target_bytes"])


def emit(sample, nll, symbols):
    print(
        "OBS "
        + json.dumps(
            dict(
                id=sample["id"],
                target_sha256=sample["target_sha256"],
                prefix_sha256=hashlib.sha256(sample["prefix"].encode()).hexdigest(),
                target_bytes=sample["target_bytes"],
                symbols=symbols,
                nll_nats=nll,
                bits_per_byte=nll / (math.log(2) * sample["target_bytes"]),
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
