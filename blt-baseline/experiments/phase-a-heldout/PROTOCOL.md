# Frozen held-out comparison

Use the 48 evaluation entries of the hardware manifest. Verify every prompt digest. Use one T4, the pinned FP16 models and the cached width-one and width-eight policies in commit a649568. Both BLT arms use visible-first streaming, entropy-score reuse and full-prefix target arbitration at margin 0.0625. No parameter selection on this split.

Generate the uncached 128-symbol BLT reference once per prompt and trim at the first EOS. Compare each optimized request against its corresponding reference prefix. Run one warmup and three measured repetitions for each cap (32, 128) and width (1, 8), alternating width order. Record all mismatches and finish the fixed experiment to measure their incidence. A mismatch disqualifies exact-decoding promotion. Require at least 10% reduction in the sum of per-cell median completion times, at most 10% increase in first-visible p95, and equal visible-output coverage to confirm the development latency result.

Use the existing single-request vLLM streaming calibration harness with a 128-BPE-token ceiling. The first pass warms each prompt and the second supplies measured results. Compare 32- and 128-byte delivery milestones on the same prompts from 128-cap requests. List early stops and missing milestones. Use all prompt/cap cells for BLT completion and only jointly observed milestones for cross-model timing. BLT timestamps are in-process commits; Qwen timestamps include loopback streaming. Output texts differ between models. The benchmark does not measure task-quality parity or loaded serving.

## Replay

Start from the [pinned T4 hardware environment](../phase-a-hardware/REPLAY.md) and its materialized workload. The runtime root contains `blt/bin/python`, `vllm/bin/python`, `qwen/`, `blt-baseline/`, `blt-config.json`, `vllm_replay.py`, `manifest.json`, and `workload.jsonl`. Set `EXP` to the repository's absolute `blt-baseline/experiments` path. In the runtime root, prepare `stream-checked/visible_first.py` once using the hardware experiment's EOS patch. Then run:

```sh
mkdir -p heldout-replay/development/repair-stream
cp "$EXP/phase-a-heldout/evaluate.py" "$EXP/phase-a-heldout/run.sh" heldout-replay/
cp "$EXP/phase-a-development/development.py" "$EXP/phase-a-development/repair.py" heldout-replay/development/
patch -o heldout-replay/development/repair-stream/visible_repair.py stream-checked/visible_first.py < "$EXP/phase-a-development/reference-selection.patch"
sh heldout-replay/run.sh heldout-replay
python3 "$EXP/phase-a-heldout/summarize.py" manifest.json heldout-replay/blt.jsonl heldout-replay/qwen/requests.jsonl
```

For an offline check of the archived run, invoke the same summarizer with the hardware manifest and the two compressed request files in this directory. It independently compares the generated symbol arrays and checks for missing or duplicate requests.
