"""Materialize byte-exact Phase A prompts from pinned source documents."""

import argparse
import hashlib
import json
import random
import re
from pathlib import Path
from urllib.request import Request, urlopen

WIKI = "b04c8d1ceb2f5cd4588862100d08de323dccfbaa"
CPYTHON = "f6650f9ad73359051f3e558c2431a109bc016664"
MODULES = """argparse ast base64 bisect calendar cmd code codecs codeop colorsys
configparser contextlib copy csv dataclasses difflib dis enum fnmatch fractions
functools genericpath glob graphlib gzip heapq hmac inspect ipaddress keyword
linecache locale mimetypes numbers pathlib pickle pprint queue random reprlib
secrets shlex shutil signal socket socketserver statistics string textwrap tokenize""".split()


def fetch(url):
    req = Request(url, headers={"User-Agent": "blt-phase-a-replay/1"})
    with urlopen(req, timeout=45) as response:
        return response.read(), response.headers


def digest(data):
    return hashlib.sha256(data).hexdigest()


def documents(domain):
    if domain == "python":
        for module in MODULES:
            path = "Lib/" + module + ".py"
            url = f"https://raw.githubusercontent.com/python/cpython/{CPYTHON}/{path}"
            data, _ = fetch(url)
            yield path, url, data.decode(), CPYTHON
    else:
        lang = {"prose": "en", "hindi": "hi"}[domain]
        import pyarrow.parquet as parquet
        from huggingface_hub import HfFileSystem

        shards = {"hi": 2, "en": 41}
        file = f"20231101.{lang}/train-00000-of-{shards[lang]:05}.parquet"
        revision_path = f"datasets/wikimedia/wikipedia@{WIKI}/{file}"
        with HfFileSystem(token=False).open(
            revision_path, "rb", block_size=2**21
        ) as stream:
            position = 0
            for batch in parquet.ParquetFile(stream).iter_batches(
                batch_size=32, columns=["id", "url", "text"]
            ):
                for article in batch.to_pylist():
                    if 150 <= position < 350:
                        yield str(article["id"]), article["url"], article["text"], WIKI
                    position += 1
                    if position >= 350:
                        return


def materialize():
    rows = []
    for domain in ("prose", "python", "hindi"):
        slots = [(band, i) for band in ("short", "long") for i in range(12)]
        rng = random.Random(42)
        rng.shuffle(slots)
        for source, url, text, revision in documents(domain):
            band, i = slots[-1]
            target = (128 + 7 * i) if band == "short" else (576 + 29 * i)
            if domain == "python":
                start = re.search(r"^(?:async )?def \w+", text, re.M)
                if not start:
                    continue
                offset = len(text[: start.start()].encode())
            else:
                offset = 0
            data = text.encode()
            if len(data) < offset + target + 128:
                continue
            prompt = data[offset : offset + target].decode("utf-8", errors="ignore")
            if (
                domain == "hindi"
                and sum("\u0900" <= c <= "\u097f" for c in prompt) < len(prompt) * 0.45
            ):
                continue
            slots.pop()
            rows.append(
                dict(
                    id=f"{domain}-{band}-{i:02}",
                    domain=domain,
                    band=band,
                    split="development" if i < 4 else "evaluation",
                    source_id=source,
                    source_url=url,
                    revision=revision,
                    document_sha256=digest(data),
                    byte_offset=offset,
                    input_bytes=len(prompt.encode()),
                    prompt_sha256=digest(prompt.encode()),
                    text=prompt,
                )
            )
            if not slots:
                break
        if slots:
            raise ValueError(f"insufficient distinct source documents in {domain}")
    ids = {(r["domain"], r["source_id"]) for r in rows}
    if len(ids) != 72 or len({r["prompt_sha256"] for r in rows}) != 72:
        raise ValueError("duplicate document or prompt")
    return sorted(rows, key=lambda r: r["id"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", required=True, type=Path)
    p.add_argument("--materialized", required=True, type=Path)
    args = p.parse_args()
    rows = materialize()
    manifest = [{k: v for k, v in row.items() if k != "text"} for row in rows]
    encoded = json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"
    if args.manifest.exists() and args.manifest.read_text() != encoded:
        raise ValueError("workload differs from frozen manifest")
    if not args.manifest.exists():
        args.manifest.write_text(encoded)
    with args.materialized.open("x") as f:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False), file=f)
