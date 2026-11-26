#!/bin/sh
# Run from the pinned Phase A host root. Supply a fresh experiment directory
# containing evaluate.py and the frozen development runner (with repair-stream).
set -eu
out=$1
export PYTHONPATH="$PWD/blt-baseline/src" XDG_CACHE_HOME="$PWD/cache" TMPDIR="$PWD/tmp" HF_HUB_OFFLINE=1 TORCHINDUCTOR_CACHE_DIR="$PWD/cache/blt-inductor" TRITON_CACHE_DIR="$PWD/cache/blt-triton"
blt/bin/python "$out/evaluate.py" prompts "$out/prompts.json"
vllm/bin/python vllm_replay.py --calibrate --weights qwen --prompts "$out/prompts.json" --out "$out/qwen"
blt/bin/python "$out/evaluate.py" blt "$out/blt.jsonl" --development "$out/development"
