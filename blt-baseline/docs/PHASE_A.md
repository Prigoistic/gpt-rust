# BLT inference validation and GPU handoff

## A100 update · 16 December 2026

The [experiment log](../reports/EXPERIMENTS.md) covers the cache trial, attribution,
precision and A6. The decoder cache missed its gate. Decoder and combined CUDA
Graph replay passed the warm development gate. See the [A6 protocol](../experiments/phase-a-routing/A6.md)
for the four-arm replay and limitations. The handoff below records the original
T4 decision and A100 trial plan.

## Milestone · 4 December 2026

The round-local decoder KV cache and both recomputation controls are ready for their first A100 run. Local verification passed all 79 tests and reproduced the published M0/M1 and official baseline summaries. The timing results below come from the Azure T4. A100 output parity, peak memory and completion latency remain unmeasured.

## What ran

| Question | Evidence | Decision |
|---|---|---|
| Do verified byte blocks improve completion? | 48 held-out documents, 768 requests including warmups. All matched full-prefix greedy BLT. Width eight saved 25.3% aggregate completion time versus cached greedy. First-visible p95 was 775.7 ms versus 776.6 ms. | Use width eight as the single-request BLT reference. [Held-out report](../experiments/phase-a-heldout/REPORT.md) |
| How far is BLT from tokenized serving? | Across 47 prompts where both models delivered 128 bytes, median delivery took 4.866 s for BLT and 0.460 s for Qwen2.5-1.5B Base through vLLM. Qwen stopped at two bytes on the remaining prompt. | Track completion and byte coverage separately. Task-quality equivalence and concurrent BLT serving remain open. [Hardware and engine settings](../experiments/phase-a-hardware/REPORT.md) |
| Where is time spent on longer prompts? | On four long development prose inputs, the nine-layer draft decoder consumed 10.13 of 25.46 profiled seconds. A live 128-position decoder window saved 17.3% against width eight with a full draft prefix. | Test local decoder KV reuse before adding routing. [Profile and controls](../experiments/phase-a-bottleneck/REPORT.md) |
| How much repeated work could a cache remove? | Holding 154 recorded proposal rounds fixed, an incremental implementation would process 20,760 decoder query rows versus 158,008 for recomputation from the same start position. | Measure wall time on the native GPU. The row count alone cannot establish a speedup. [Cache protocol](../experiments/phase-a-routing/EXPERIMENT.md) |

## Request and state flow

1. **Start streaming.** Decode greedily until the first complete nonwhitespace character. Measure first-visible latency separately from completion.
2. **Propose.** Freeze the round's global patch representations. The local decoder proposes up to eight bytes. In the cache prototype, each request owns its layer K/V buffers, positions and frozen patch projections.
3. **Verify and commit.** The full-context BLT target checks the proposals. Close target logits invoke full-prefix arbitration at a margin of 0.0625. Commit the accepted prefix and applicable correction or bonus, respecting EOS.
4. **Start the next round.** A changed anchor or frozen representation invalidates the prototype's speculative state. Committed bytes supply the next round's input. A mismatch against the saved oracle terminates the parity run and leaves the failing record on disk.

The checkpoint restricts each decoder cross-attention query to two projected keys from its assigned patch. The routing experiment therefore concerns **local self-attention**. Its control compares the same read budget under recency and ideal block selection.

## Verify this branch locally

From the repository root, use Python 3.12 or later with CPU-capable PyTorch, pytest and the system `patch` utility. The commands below use the repository virtual environment.

```sh
.venv/bin/python blt-baseline/scripts/verify_published.py
.venv/bin/python -m pytest -c blt-baseline/pyproject.toml blt-baseline/tests blt-baseline/experiments -q
```

The first command checks the original M0/M1 evidence. The test suite also regenerates six Phase A JSON summaries from checked-in records, including the held-out timing, the failed development parity fixture and the fixed-trace cache accounting. Local tests exercise cache resets, positional offsets, rejection handling and sparse selection controls. They require neither model weights nor SSH access. CUDA latency requires a separate native replay.

## First A100 run

1. Record the GPU model and count, driver, available memory, OS and dependency versions. Use a run-local copy of the hardware replay configuration. Set `flex_kernel_policy` to `upstream` for the initial A100 run and record the effective policy. The archived T4 configuration uses `t4`.
2. Recreate or verify the [pinned GPU environment and checkpoint digests](../experiments/phase-a-hardware/REPLAY.md). Prepare the [width-eight development runner and oracles](../experiments/phase-a-development/PROTOCOL.md).
   Before timing, compare full-prefix greedy IDs on the A100 with the saved T4 oracle for the same prompt. Check the rolling, fixed-start and cached paths against the A100 reference. Preserve the prompt, first differing position and both continuations if the outputs diverge.
3. Follow the [cache trial commands](../experiments/phase-a-routing/EXPERIMENT.md#replay) with a fresh output directory. Expect 96 records across eight development prose prompts, three implementations, one warmup and three timed repetitions. Retain the request file and summary together.
4. Advance the cache if every committed byte matches the native oracle and aggregate long-prose completion time falls by at least 10% against **each** control, rolling-window and fixed-start recomputation. If it passes, extend to all 24 development prompts and both output caps. Preserve the first mismatch for diagnosis if parity fails.
5. After the cache decision, collect real query tensors outside the timed pass. Compare dense attention, a recent slice and ideal blocks at 32 and 64 keys. Include gather cost. A live router requires an end-to-end verified gain over the best control; synthetic attention mass is only a mechanism check.

The saved branch is a research checkpoint. The deployed configurations, workload scope and statistical denominators are recorded in each linked experiment.
