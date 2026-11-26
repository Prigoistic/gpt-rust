#!/bin/sh
set -eu
out=$1
export PYTHONPATH="$PWD/blt-baseline/src" XDG_CACHE_HOME="$PWD/cache" TMPDIR="$PWD/tmp" HF_HUB_OFFLINE=1 TORCHINDUCTOR_CACHE_DIR="$PWD/cache/blt-inductor" TRITON_CACHE_DIR="$PWD/cache/blt-triton"
patch -o "$out/draft_window.py" stream-checked/visible_first.py < "$out/draft-window.patch"
blt/bin/python "$out/window_control.py" "$2" "$3" "$out/window.jsonl"
