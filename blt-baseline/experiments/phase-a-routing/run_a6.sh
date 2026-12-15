#!/usr/bin/env bash
# Start in a fresh Phase A runtime root. The external collector owns teardown.
set -eEuo pipefail
exp=blt-baseline/experiments
routing=$exp/phase-a-routing
hardware=$exp/phase-a-hardware
dev=$exp/phase-a-development
export PYTHONPATH="$PWD/blt-baseline/src:$PWD/a6-stream"
python_bin=${BLT_PY:-blt/bin/python}
prepare() {
    mkdir a6-stream stream-checked "$dev/repair-stream"
    patch -o stream-checked/visible_first.py "$exp/b1-fixed-width/stream/visible_first.py" < "$hardware/eos-stream.patch"
    patch -o "$dev/repair-stream/visible_repair.py" stream-checked/visible_first.py < "$dev/reference-selection.patch"
    patch -o a6-stream/round_stream.py stream-checked/visible_first.py < "$routing/round-stream.patch"
    PYTHONPATH="$PYTHONPATH:$PWD/stream-checked:$PWD/$dev/repair-stream:$PWD/$dev" "$python_bin" -c 'import round_stream, visible_first, visible_repair, development, repair'
    "$python_bin" "$routing/a6.py" --help
}

if [[ ${1:-} == --prepare-only ]]; then
    prepare
    exit 0
fi
mkdir result
log() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$*" >> result/progress.log; }
trap 'log FAILED' ERR
exec > result/run.log 2>&1
log preflight
prepare
cp "$hardware/manifest.json" .
cp a100_oracle.jsonl blt-config.json "$routing"/{a6.py,draft_graphs.py,summarize_a6.py,a6_trace.py,round_cache.py,run_a6.sh} result/
sha256sum "$routing"/*.py "$dev"/*.py a6-stream/*.py "$dev"/repair-stream/*.py stream-checked/*.py > result/source.sha256
printf '%s  %s\n' d74009f64289bf4cd85a386e5c9cb06adabd5e321da1c64aa3e8ea373d1bc7cb a100_oracle.jsonl | sha256sum -c -
"$python_bin" - <<'PY' > result/environment.json
import hashlib, json, pathlib, sys, torch, xformers
cfg=json.loads(pathlib.Path("blt-config.json").read_text())
if cfg["dtype"]!="fp16" or cfg["flex_kernel_policy"]!="upstream" or cfg["upstream_revision"]!="9774ed4fcc78313f9f218295f3d7e4decdadf2ae":
    raise ValueError("unexpected A6 configuration")
if torch.cuda.device_count()!=1 or "A100" not in torch.cuda.get_device_name(0):
    raise RuntimeError("expected one visible A100")
weights={}
pins=pathlib.Path("blt-baseline/experiments/phase-a-hardware/blt-sha256.txt").read_text().splitlines()
for key,line in zip(("blt_snapshot","entropy_snapshot"),pins,strict=True):
    with (pathlib.Path(cfg[key])/"model.safetensors").open("rb") as f:
        weights[key]=hashlib.file_digest(f,"sha256").hexdigest()
    if weights[key]!=line.split()[0]:
        raise ValueError(key)
print(json.dumps(dict(python=sys.version,torch=torch.__version__,cuda=torch.version.cuda,xformers=xformers.__version__,gpu=torch.cuda.get_device_name(0),weights=weights)))
PY
nvidia-smi > result/host.txt
nsys --version >> result/host.txt
if [[ ! -s workload.jsonl ]]; then
    "$python_bin" "$hardware/workload.py" --manifest manifest.json --materialized workload.jsonl
fi
log smoke
"$python_bin" "$routing/a6.py" a100_oracle.jsonl result/smoke.jsonl --smoke
log profile
nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --cuda-graph-trace=node \
    --capture-range=cudaProfilerApi --capture-range-end=stop --output=result/a6 \
    "$python_bin" "$routing/a6.py" a100_oracle.jsonl result/profile.jsonl --profile
nsys export --type sqlite --output=result/a6.sqlite result/a6.nsys-rep
"$python_bin" "$routing/a6_trace.py" result/a6.sqlite > result/trace.json
log timing
"$python_bin" "$routing/a6.py" a100_oracle.jsonl result/timing.jsonl
"$python_bin" "$routing/summarize_a6.py" result/timing.jsonl a100_oracle.jsonl > result/summary.json
log "all arms done"
