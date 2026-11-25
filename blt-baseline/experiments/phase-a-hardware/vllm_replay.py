"""Replay pinned raw prompts against a private vLLM completion server on one GPU."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from urllib.error import URLError
from urllib.request import Request, urlopen

PORT = 18736
URL = f"http://127.0.0.1:{PORT}"
MODEL = "phase-a-qwen"


def generate(item, max_tokens=32):
    name, prompt = item
    payload = dict(
        model=MODEL,
        prompt=prompt,
        temperature=0,
        max_tokens=max_tokens,
        stream=True,
        stream_options={"include_usage": True},
    )
    request = Request(
        URL + "/v1/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    start = time.perf_counter()
    pieces = []
    milestones = {}
    emitted_bytes = 0
    first = visible = reason = usage = None
    done = False
    with urlopen(request, timeout=180) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                done = True
                break
            frame = json.loads(data)
            usage = frame.get("usage") or usage
            for choice in frame.get("choices", []):
                piece = choice["text"]
                now = time.perf_counter() - start
                if piece and first is None:
                    first = now
                if piece.strip() and visible is None:
                    visible = now
                emitted_bytes += len(piece.encode())
                for budget in (32, 128):
                    if emitted_bytes >= budget and budget not in milestones:
                        milestones[budget] = now
                pieces.append(piece)
                reason = choice["finish_reason"] or reason
    text = "".join(pieces)
    if not done or reason not in {"length", "stop"} or not usage:
        raise RuntimeError(f"incomplete stream for {name}")
    return dict(
        prompt=name,
        input_bytes=len(prompt.encode()),
        output=text,
        output_bytes=len(text.encode()),
        milestones=milestones,
        input_ids_count=usage["prompt_tokens"],
        output_ids_count=usage["completion_tokens"],
        first_byte_s=first,
        first_visible_s=visible,
        seconds=time.perf_counter() - start,
        stop=reason,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("weights", "prompts", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument(
        "--calibrate",
        action="store_true",
        help="six development prompts, 128 BPE-token cap",
    )
    args = p.parse_args()
    import sys

    cmd = [
        sys.executable,
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        str(args.weights.resolve()),
        "--served-model-name",
        MODEL,
        "--host",
        "127.0.0.1",
        "--port",
        str(PORT),
        "--dtype",
        "half",
        "--max-model-len",
        "4096",
        "--max-num-seqs",
        "8",
        "--max-num-batched-tokens",
        "4096",
        "--gpu-memory-utilization",
        "0.85",
        "--seed",
        "42",
        "--disable-log-requests",
        "--disable-frontend-multiprocessing",
        "--generation-config",
        "vllm",
    ]
    env = dict(
        os.environ,
        VLLM_USE_V1="0",
        VLLM_ATTENTION_BACKEND="XFORMERS",
        HF_HUB_OFFLINE="1",
        VLLM_NO_USAGE_STATS="1",
        DO_NOT_TRACK="1",
        TOKENIZERS_PARALLELISM="false",
    )
    prompts = list(json.loads(args.prompts.read_text()).items())
    args.out.mkdir(exist_ok=False)
    started = time.perf_counter()
    with (
        (args.out / "server.log").open("w") as log,
        (args.out / "requests.jsonl").open("x") as out,
    ):

        def emit(**row):
            print(json.dumps(row, ensure_ascii=False), file=out, flush=True)

        with subprocess.Popen(
            cmd, env=env, stdout=log, stderr=subprocess.STDOUT
        ) as server:
            try:
                while True:
                    if server.poll() is not None or time.perf_counter() - started > 360:
                        raise RuntimeError("server startup failed; inspect server.log")
                    try:
                        with urlopen(URL + "/v1/models", timeout=2) as response:
                            names = [m["id"] for m in json.load(response)["data"]]
                            if MODEL in names:
                                break
                    except (URLError, TimeoutError):
                        pass
                    time.sleep(1)
                emit(
                    event="ready",
                    startup_s=time.perf_counter() - started,
                    command=cmd,
                    prompts_sha256=hashlib.sha256(
                        args.prompts.read_bytes()
                    ).hexdigest(),
                )
                if args.calibrate:
                    for rep in range(2):
                        for item in prompts:
                            emit(
                                event="calibration",
                                rep=rep,
                                **generate(item, max_tokens=128),
                            )
                    return
                for item in prompts:
                    emit(event="warmup", **generate(item))
                reference = {}
                for rep, order in enumerate(((1, 2, 4, 8), (8, 4, 2, 1), (2, 8, 1, 4))):
                    for concurrency in order:
                        wave = time.perf_counter()
                        with ThreadPoolExecutor(max_workers=concurrency) as workers:
                            rows = list(workers.map(generate, prompts))
                        elapsed = time.perf_counter() - wave
                        for row in rows:
                            expected = reference.setdefault(
                                row["prompt"], row["output"]
                            )
                            emit(
                                event="request",
                                rep=rep,
                                concurrency=concurrency,
                                same_as_first=expected == row["output"],
                                **row,
                            )
                        emit(
                            event="wave",
                            rep=rep,
                            concurrency=concurrency,
                            seconds=elapsed,
                            requests=len(rows),
                            output_bytes=sum(r["output_bytes"] for r in rows),
                        )
            finally:
                server.terminate()
                try:
                    server.wait(timeout=25)
                except subprocess.TimeoutExpired:
                    server.kill()


if __name__ == "__main__":
    main()
