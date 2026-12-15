#!/bin/sh
# Run on Linux x86_64 with uv and a Python 3.12 interpreter.
set -eu
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
target=${1:?provide a new directory on the GPU host}
python_headers_present() {
    python3.12 -c 'from pathlib import Path; import sysconfig; raise SystemExit(not (Path(sysconfig.get_path("include")) / "Python.h").is_file())'
}
if ! python_headers_present; then
    if [ "$(id -u)" -ne 0 ]; then
        set -- sudo
    else
        set --
    fi
    "$@" apt-get update
    "$@" apt-get install -y --no-install-recommends python3.12-dev
    if ! python_headers_present; then
        echo "Python.h is missing from the selected Python 3.12 include directory" >&2
        exit 1
    fi
fi
mkdir "$target"
uv venv --python python3.12 "$target/blt"
uv pip install --python "$target/blt/bin/python" --no-deps --index-url https://download.pytorch.org/whl/cu128 'torch==2.10.0+cu128'
uv pip install --python "$target/blt/bin/python" --no-deps -r "$here/blt-freeze.txt"
uv pip check --python "$target/blt/bin/python"
uv venv --python python3.12 "$target/vllm"
uv pip install --python "$target/vllm/bin/python" --no-deps -r "$here/vllm-freeze.txt"
uv pip check --python "$target/vllm/bin/python"
