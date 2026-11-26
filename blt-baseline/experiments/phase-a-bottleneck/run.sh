#!/bin/sh
set -eu
out=$1
export PYTHONPATH="$PWD/blt-baseline/src" XDG_CACHE_HOME="$PWD/cache" TMPDIR="$PWD/tmp" HF_HUB_OFFLINE=1 TORCHINDUCTOR_CACHE_DIR="$PWD/cache/blt-inductor" TRITON_CACHE_DIR="$PWD/cache/blt-triton"
blt/bin/python "$out/bottleneck.py" "$2" "$3" "$out/requests.jsonl"
