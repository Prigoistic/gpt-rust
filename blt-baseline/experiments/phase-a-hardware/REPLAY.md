# Reproducing the T4 Phase A runs

Run on Linux x86-64 with Python 3.12, one T4, the driver and OS recorded in host.txt, and ample disk space for two separate environments and their download caches. The reference harness and unchanged B1 generator come from gpt-rust commit ea40508. Run this experiment from its own directory. Keep each engine alone on the GPU.

## Environments and model files

Run `sh install.sh /absolute/new/environment-directory`. Set BLT_PY and QWEN_PY to the respective absolute environment python executables. The installed version sets are recorded in blt-freeze.txt and vllm-freeze.txt. The BLT framework wheel comes from the official cu128 index. The vLLM framework wheel comes from PyPI and uses CUDA 12.4. Source checkpoint files were shared read-only with the earlier BLT deployment. Package environments and the native source checkout were rebuilt independently.

Check out facebookresearch/blt at 9774ed4fcc78313f9f218295f3d7e4decdadf2ae. Download or reuse the authorized facebook/blt-1b and facebook/blt-entropy revisions in blt-config.json. Match their safetensors digests to blt-sha256.txt. Copy blt-config.json to your run directory and update its upstream, model snapshot, entropy snapshot and diagnostic-workload paths to the equivalent local locations. Keep numerical and patcher options unchanged. Set CFG to that copy. Set EXPERIMENTS to the absolute path of the checkout's blt-baseline/experiments directory and set PYTHONPATH to blt-baseline/src for native runs. The native loader attaches the entropy model in fp32 and enables realtime patching. The pinned training configuration uses entropy cutoff 1.335442066192627, monotonicity false, no secondary threshold and no maximum patch length. The declared patch_size is 4.5. Realized prefill patch counts by length are in blt-results.jsonl.

Acquire Qwen2.5-1.5B base and its tokenizer together at 8faed761d45a263340a0528343f099c05c9a4323. From the working directory containing the destination qwen folder:

```sh
"$QWEN_PY" -c 'from huggingface_hub import snapshot_download; snapshot_download("Qwen/Qwen2.5-1.5B", revision="8faed761d45a263340a0528343f099c05c9a4323", local_dir="qwen", token=False, allow_patterns=["*.json","*.safetensors","merges.txt"])'
sha256sum -c qwen-sha256.txt
```

Serve only on loopback. The vLLM harness starts a fresh server, verifies readiness and stops its own process when finished. Reserve port 18736. Use a fresh output path for each invocation. Allow time for initial loading and compilation.

## Archived regression and workload calibration

```sh
"$BLT_PY" blt_replay.py --config "$CFG" --experiments "$EXPERIMENTS" --prompts fresh.json --out replay-native.jsonl
"$QWEN_PY" vllm_replay.py --weights qwen --prompts fresh.json --out replay-qwen
"$BLT_PY" workload.py --manifest manifest.json --materialized workload.jsonl
mkdir replay-stream
patch -o replay-stream/visible_first.py "$EXPERIMENTS/b1-fixed-width/stream/visible_first.py" < eos-stream.patch
"$BLT_PY" blt_calibrate.py --config "$CFG" --experiments "$EXPERIMENTS" --workload workload.jsonl --stream replay-stream --out replay-calibration.jsonl
"$BLT_PY" -c 'import json; rows=map(json.loads,open("workload.jsonl")); json.dump({r["id"]:r["text"] for r in rows if r["split"]=="development" and r["id"].endswith("-00")},open("six.json","x"),ensure_ascii=False)'
"$QWEN_PY" vllm_replay.py --weights qwen --prompts six.json --out replay-qwen-calibration --calibrate
```

The frozen manifest contains exact source revisions, document IDs, byte offsets, full document hashes and prompt hashes. Immutable Wikipedia parquet files and tagged CPython sources regenerate prompts. The initial dataset-viewer extraction was independently checked against the pinned parquet files. The materialized JSONL SHA-256 was e7ab7a806c30d1f47fb4e47522039ed9f2fd9990eeb54e9130f764e3a03dec98. Only identifiers and hashes for the external source text are stored in the repository. A 72-document convenience sample supports controlled engineering experiments. The deterministic early Wikipedia rows and standard-library code limit distributional claims.

The vLLM sweep uses FCFS scheduling, max eight engine sequences, 4096 context positions, a 4096-token batch budget, no quantization, half precision and KV dtype auto. Tensor and pipeline parallelism are both one. CUDA graphs and xFormers are confirmed in the server log. The twelve-input waves use closed-loop client workers. Elapsed wave time includes fill and drain. Request timing begins in the worker before HTTP submission. The native run uses direct, batch-one, single-request execution. Time to 32 delivered bytes is measured at host-visible commit in BLT and at received nonempty SSE chunks in vLLM. Cross-engine timing includes differences in execution surface and generated text.

## Conditional likelihood control

```sh
"$BLT_PY" score_fixture.py prepare --manifest manifest.json --weights qwen --fixtures score-stable.json
VLLM_USE_V1=0 VLLM_ATTENTION_BACKEND=XFORMERS HF_HUB_OFFLINE=1 "$QWEN_PY" score_fixture.py qwen --weights qwen --fixtures score-stable.json
HF_HUB_OFFLINE=1 "$BLT_PY" score_fixture.py blt --config "$CFG" --fixtures score-stable.json
```

The scoring fixture uses the nearest preceding whitespace split with a stable tokenizer prefix and an exact round trip. Each target contains up to 48 bytes, ending on a complete UTF-8 code point. This score-only choice keeps the ordinary timing prompts unchanged. Use the OBS records and aggregate the negative log probabilities before dividing by total target bytes and log(2). Qwen scores its canonical tokenization. BLT scores native byte symbols with the full softmax over all symbols. Both see the same text. Six short continuations give an implementation check, with no downstream quality margin established.
