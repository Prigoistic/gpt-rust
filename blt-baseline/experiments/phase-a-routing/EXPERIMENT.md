# Should the BLT drafter route its cache?

## What the existing model permits

The pinned BLT-1B configuration (8134b32f0b1d25d1248c30e8c7bdfd442d3bb380) has nine local decoder layers and a 512-position local causal self-attention window. For decoder cross-attention, the checkpoint sets cross_attn_window_decoder to null and cross_attn_k to two. In the pinned upstream implementation (9774ed4), create_patch_mask_from_ids uses equality between the query's patch ID and the key's patch ID when the window is null. Repeating each mask entry twice permits precisely the two projected keys of that assigned patch on a valid row. A CPU execution of that upstream mask function on 17 distinct patch IDs confirmed exactly two allowed subkeys in every row (mask.json). A hierarchy across older patches would change this model's attention mask. Reusing the two patch projections is a separate, compatible intervention.

The local self-attention cache is the candidate for sparse routing. Keep the full target, entropy guard, numerical arbitration, commit and rollback policy fixed. The published held-out split stays out of this decision.

## A. Can within-round state reuse beat full recomputation?

Use the eight development prose documents, width eight and a 128-symbol output cap. Each prompt gets a warmup and three rotated timed passes for each implementation. Include request-private state construction, GPU synchronization and actual target verification in elapsed time.

| Arm | Local decoder query rows | Purpose |
|---|---|---|
| Rolling | Recompute the most recent 128 rows on each proposal | Previously measured live baseline |
| Fixed start | Start with the same 128 rows, then recompute from that start through the new byte. Reuse frozen patch projections | Matched control for positions and visible history |
| Cached | Same fixed start and patch projections, append each new byte with per-layer post-RoPE K/V | Isolate self-attention cache reuse |

Use a request-private decoder wrapper. Invalidate all layer histories and patch projections when the round anchor or frozen latents change, including after rejection. Preserve positional offsets. On an EOS-containing suffix use the full masked round recomputation. Keep the local encoder and its full input identical in all arms. FP16 kernel shapes can change draft logits. Record proposals, acceptance and committed IDs; exact parity applies to committed output. An effective cache must beat the rolling baseline as well as its matched fixed-start control. Stop on the first divergent committed sequence and preserve the failed row.

Advance from this engineering pilot if every committed ID matches the full-prefix oracle and cached execution saves at least 10% on the aggregate paired long-prose completion time against both controls. Then repeat on all 24 development prompts and both output lengths and check first-visible p95, memory and bytes/s before wider validation. The threshold is a proposed engineering decision rule.

## B. Can a query outperform recency at equal read cost?

If the cache is viable, capture post-RoPE Q/K and V at a real append position. The pilot sampler takes the first eligible 131-key append per document and layer. Start with 32 and 64 keys, 16-key contiguous blocks and the most recent block mandatory. The oracle selects the remaining blocks per head by their true dense attention probability mass. Use complete blocks aligned to the newest end for both sparse controls; neither sparse control includes the partial oldest block. The oracle optimizes retained mass under these constraints. Value-vector error and target-verified generation are separate outcomes.

Compare dense cached attention, a contiguous recent slice, and oracle-selected K/V with the real gather. Determine oracle indices before timing; charge gather and attention to the oracle. Use the same kernel API, dtype and hardware for all three. Record attention mass, relative output error and GPU elapsed time. These are component measurements on fixed queries. Before implementing a router, replay an ideal sparse arm end to end on its own evolving proposal trajectory. Measure that trajectory with dense score selection offline, then replay the same decisions and charge all sparse reads; validate proposal history, rejection boundaries and committed IDs. The archived live full-context proposal tape cannot supply these indices.

Advance a learned or hierarchical router only if the ideal arm preserves committed output and improves end-to-end milliseconds per committed byte over the best dense or recent-only control by at least 10% on the intended workload. Include live index updates, selection, gather and per-request storage in the subsequent router trial. Expand lengths within the checkpoint context and test mixed concurrency before making a scaling claim. If the ideal arm wins only on mass, defer routing.

## Results available now

The eight saved T4 proposal traces contain 154 rounds and 1,202 proposals. Fixing the original round trajectories, the expanding-prefix control would evaluate 158,008 decoder query rows. A 128-row prefill plus incremental append would evaluate 20,760, or 86.9% fewer. The rolling 128-row implementation would evaluate 153,856 rows on these same traces. These are counts derived from recordings, not measured runtimes. A changed proposal trajectory, an EOS fallback or shape-dependent numerical differences can change the realized counts.

On those traces, 1,048 append queries have 138,296 eligible causal self keys in total under the proposed round policy. A 128-key budget can omit only 4,152 key visits (3.0%). A 64-key budget can omit 71,224 (51.5%). These denominators concern append self-attention only. The original 512-position architectural window and the proposed 128-position round prefill are different limits. Neither percentage predicts seconds saved.

Synthetic CPU controls (16 heads) kept 64 of 135 keys. When all logits were equal, both policies retained 47.4% of the attention mass. When the constructed signal was in an older eligible block, the oracle retained 99.95% versus 0.06% with recency. With the signal in a recent block, both retained more than 99.9%. These controls verify that the selector responds to query relevance at a fixed budget. They do not establish how pretrained BLT distributes its attention. CPU tests also exercised KV append equivalence, capacity, reset and positional offsets.

The Azure T4 SSH endpoint timed out during this run. Native cache timing, BLT query captures, sparse GPU latency and the end-to-end routing decision remain pending. The full GPU paths have not been validated on the model.

## Replay

Locally run `python trace_audit.py`, `python sparse_probe.py` and `python -m unittest -v test_mechanisms`. The first command reads the sibling phase-a-bottleneck archive. Run `python mask_check.py /path/to/pinned/config.json /path/to/pinned/blt` to reproduce the mask check.

On the pinned Phase A host, use its native environment and materialized workload. Set EXP to the absolute repository experiments directory and DEV to the prepared phase-a-development replay directory containing repair-stream. Run in the pinned runtime root. Set PYTHONPATH to its blt-baseline/src. Use a fresh output directory.

```sh
mkdir cache-trial
cp "$EXP/phase-a-routing/"*.py "$EXP/phase-a-bottleneck/bottleneck.py" cache-trial/
patch -o cache-trial/round_stream.py stream-checked/visible_first.py < "$EXP/phase-a-routing/round-stream.patch"
patch -o cache-trial/draft_window.py stream-checked/visible_first.py < "$EXP/phase-a-bottleneck/draft-window.patch"
blt/bin/python cache-trial/gpu_run.py "$DEV" "$EXP/phase-a-development/repair.jsonl" cache-trial/native.jsonl
blt/bin/python cache-trial/summarize_gpu.py cache-trial/native.jsonl "$EXP/phase-a-development/repair.jsonl"
```

After assessing the cache gate, collect real append-query tensors in a separate untimed process:

```sh
blt/bin/python cache-trial/capture_queries.py "$DEV" "$EXP/phase-a-development/repair.jsonl" cache-trial/captures
blt/bin/python cache-trial/sparse_probe.py --captures cache-trial/captures > cache-trial/sparse.json
```


## A100 launch attribution

Use the prepared replay root and the eight-prompt A100 oracle from the pilot. Use the fixed-start arm on `prose-long-00`, with a 16-byte cap and one unprofiled warmup. The driver requires the archived A100 continuation prefix before and after capture. The bootstrap installs the Python 3.12 headers needed for Triton on Ubuntu if they are missing.

```sh
nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none \
  --capture-range=cudaProfilerApi --capture-range-end=stop --output=result/attribution \
  blt/bin/python cache-trial/profile_attribution.py "$DEV" result/a100_oracle.jsonl result/attribution_ids.json
nsys export --type sqlite --output=result/attribution.sqlite result/attribution.nsys-rep
blt/bin/python cache-trial/summarize_attribution.py result/attribution.sqlite > result/attribution.json
```

Keep the capture, SQLite, parity record and summary together. The summary charges each kernel to the smallest BLT NVTX range on its issuing CPU thread at launch time. The counts and durations are exclusive, so kernels issued during entropy forward are charged there even when a patcher or recheck range encloses the launch. Unlinked launches remain visible as `unattributed`. Kernel durations are summed in nanoseconds. Use CUDA API, synchronization and GPU timelines to investigate gaps. Use separate unprofiled trials for completion latency.
