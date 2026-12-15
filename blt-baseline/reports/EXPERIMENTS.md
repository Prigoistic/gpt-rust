# BLT experiment log

**16 December 2026 · Phase A.** Decoder CUDA Graph replay passed the
development gate. Next, measure how often graphs can be reused across unseen
prompts and how long it takes to recover their setup cost.

## A6 · Draft CUDA Graphs

On one A100 PCIe 40 GB, the combined arm saved 24.38% on long prose.
Decoder replay alone saved 22.38% and beat eager execution in all 32 paired
timed comparisons. Encoder replay alone missed the 10% threshold.

| Draft replay | Long prose (s) | Short prose (s) | Long saving | First-visible p95 (ms) | Decision |
|---|---:|---:|---:|---:|---|
| Eager | 14.971 | 13.107 | — | 174.04 | Reference |
| Encoder | 14.747 | 12.787 | 1.50% | 173.64 | Defer alone |
| Decoder | 11.621 | 10.012 | 22.38% | 173.92 | Advance |
| Both | 11.321 | 9.673 | 24.38% | 174.41 | Advance |

Each time sums four per-prompt medians for 128 output bytes. The [protocol](../experiments/phase-a-routing/A6.md)
used one warmup and four rotated timed repetitions per arm on eight
development prompts. First-visible p95 pools the 32 timed requests per arm.
Both advancing arms stayed within the 5% startup regression limit.

* **Correctness.** All 160 matrix requests, 20 smoke requests and eight
  profile requests matched the A100 oracle prefix, eager proposals and target
  patch lengths. No eager fallback occurred in a graph-enabled stage.
* **Mechanism.** In the separate 16-byte prose-long-00 profile, decoder-only
  replay cut decoder launches from 4,572 to 1,692. Decoder wall time fell
  from 229.31 to 141.65 ms. Recorded GPU activity fell from 34.73 to 33.68 ms.
  The uncovered interval includes host work and synchronization.
* **Scope.** Graphs were warmed separately for each prompt. Setup and replay
  checks took 8.59 s across eight prompts, excluded from timed measurements.
  Incremental graph allocation peaked at 681 MiB. All timed arms shared the
  resident bank. Cold starts, unseen shapes and concurrent serving remain open.
* **Environment.** The host ran on 15 December UTC (16 December IST), with
  driver 580.178.04, CUDA 12.8, PyTorch 2.10.0 and Nsight Systems 2024.6.2.
  The first workload attempt lacked PyArrow in system Python. The pinned BLT
  environment reproduced the frozen workload. The prior A100 oracle was unchanged.

Review the [request measurements](evidence/a100/a6/requests.jsonl),
[summary](evidence/a100/a6/summary.json), [Nsight ranges](evidence/a100/a6/trace.json),
[environment](evidence/a100/a6/environment.json) and [source and archive hashes](evidence/a100/a6/manifest.json).

## Earlier A100 series

All five runs used an A100 PCIe 40 GB, driver 595.112.07 and upstream BLT
`9774ed4fcc78313f9f218295f3d7e4decdadf2ae`. Dates follow the captured host
clock. The [manifest](evidence/a100/manifest.json) maps each run to the local
archive, original checksum list digest and selected source file hashes.
The repository starting point was 0c77a37. Later probes ran from working
copies. Their recorded hashes identify the scripts where available.

| Date | Test and evidence | Observation | Decision |
|---|---|---|---|
| Dec 9 | [Cache](evidence/a100/cache.jsonl) | 96/96 exact against the [A100 oracle](evidence/a100/oracle.json). Long prose saved 0.45% against fixed and 2.58% against rolling. | Failed the 10% requirement against both. Sparse probing skipped. |
| Dec 9 | [NVTX attribution](evidence/a100/attribution.json) | Entropy forward accounted for 288.14 ms or 77.38% of summed kernel duration, including 229.88 ms of SGEMM. | Test entropy precision. |
| Dec 9 | [Precision screen](evidence/a100/precision.jsonl) | Both variants matched all 24 output sequences. TF32 matched 479/479 boundary calls. FP16 matched 461/479. All 18 misses occurred on prose-long-00. | Reject unguarded FP16. Isolate TF32 to entropy for timing. |
| Dec 12 | [Paired timing](evidence/a100/latency.jsonl) and [FP16 diagnosis](evidence/a100/diagnosis.json) | 72/72 timed pairs matched. Median paired saving 2.59%. Median completion 3.324 → 3.170 s. First-visible p95 183.9 → 177.5 ms. | Keep TF32 as a candidate. No held-out inference claim. |
| Dec 12 | [Launch trace](evidence/a100/trace.json) and [encoder timing](evidence/a100/graphs.json) | Decoder accounted for 220.10 of 272.15 ms of draft activity gaps. Exact encoder replay took 0.271 vs 0.600 ms per step, a 2.21× isolated speedup. | Measure decoder replay and full requests separately. |

### Interpretation and exceptions

* **Cache.** The first preflight lacked Python headers. Installing python3.12-dev
  resolved it. The T4 reference gate then stopped at prose-short-00, byte offset
  90. Seven other prompts matched across GPUs. The cause remains unresolved.
  The [protocol](../experiments/phase-a-routing/EXPERIMENT.md) used a fresh
  same-GPU reference. Each arm ran four short and four long prompts with one
  warmup and three timed repeats. Long totals sum per-prompt median elapsed
  times for four prompts, rolling 15.194 s, fixed 14.868 s and cached 14.801 s.
* **Precision.** The initial screen used wider precision settings. Only the
  follow-up scoped TF32 to entropy forward. Each of 24 development prompts
  had one warmup and three timed repeats per mode, each producing 128 bytes.
  Rep 0 is warmup in both timing matrices. Pair by prompt and repeat before
  computing the median of 1 − TF32 seconds / FP32 seconds. Visible p95 uses
  nearest rank. FP16 added a boundary at 96. Score 95 rose from 1.334239
  to 1.335938 across a 1.335442 cutoff. FP32 reduction of FP16 logits still
  gave 1.335963, so changing reduction precision alone did not fix it.
* **Profiles.** Attribution and launch traces are separate fixed-start,
  16-step prose-long-00 captures. Kernel duration and wall time have different
  denominators. The decoder range sits inside draft. Gaps measure uncovered
  time after unioning recorded kernels, copies and memsets. Decoder launch
  APIs occupied 40.52 ms across 4,572 calls. The trace cannot attribute every
  gap to launch cost.
* **Graphs.** A single 578-position shape, two inputs, four warmup steps and
  nine batches of 64 steps per arm. Timing excludes 30.30 ms setup and
  includes replay input copying. A separate 16-step profile recorded 320
  eager launches versus 16 graph launches. No decoder or full-request graph
  result is available.

## Earlier measurements

| Question | Reports |
|---|---|
| Native reference and entropy execution | [M0](M0_BASELINE.md), [M1](M1_ENTROPY.md), [published comparisons](PUBLISHED_BASELINES.md) |
| Multi-byte generation and reuse | [B1](../experiments/b1-fixed-width/REPORT.md), [incremental cache](../experiments/incremental-cache/REPORT.md), [global patch cache](../experiments/global-patch-cache/REPORT.md), [verified suffix](../experiments/verified-suffix-drafting/REPORT.md) |
| Phase A controls and selection | [Hardware](../experiments/phase-a-hardware/REPORT.md), [bottlenecks](../experiments/phase-a-bottleneck/REPORT.md), [development](../experiments/phase-a-development/REPORT.md), [held-out](../experiments/phase-a-heldout/REPORT.md) |

## Verification and future runs

From `blt-baseline/` run the offline checks with Python 3.

```sh
python3 scripts/verify_published.py
python3 scripts/verify_a100.py
python3 scripts/verify_a6.py
```

The A6 verifier checks the schedule, parity digests, timing statistics,
replay counts, decisions and range accounting. Digests cover compact JSON
arrays of IDs, proposals and patch lengths. The original 24 files passed
SHA-256 verification and SQLite passed `PRAGMA quick_check`. The public
projection excludes model outputs and raw traces. Recomputing ranges from
scratch requires the original SQLite database.

The earlier A100 check recomputes aggregates and compares SHA-256 digests of compact
JSON integer ID arrays. It checks the exported observations only. The original
89 files passed checksum verification and four SQLite databases passed
`PRAGMA quick_check` during export. Original hashes apply to the private files.
The portable records omit payloads, credentials and machine paths.

For each new run, append a dated row with the hypothesis, baseline, workload,
precision, hardware, warmup policy, parity result, performance gate and decision.
Record failed attempts and skipped arms. Add the source revision, environment,
script hashes and compact measurements under a new run key. Keep raw Nsight
captures, databases, command logs, model files and generated content in the
private archive. Verify the archive before releasing the machine.
