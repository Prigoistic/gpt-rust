# Cached BLT draft cost and verified suffix copying

Single Azure Tesla T4, BLT-1B, greedy output, 32 symbols per request. The target retains the previously tested global KV and incremental entropy paths.

## Where the time goes

We placed CUDA events around the existing target and draft calls, and around selected submodules. Each of the six B1 regression prompts ran once at widths 1 and 4 after obtaining its reference output. These inclusive stream intervals can contain host launch delays. Nested categories overlap. Use the separate uninstrumented benchmark for request latencies.

| Stage | Cached greedy, share of instrumented request | Cached width 4 |
|---|---:|---:|
| Sequential local proposals, including their decoder | n/a | 30–49% |
| Decoder inside those proposals | n/a | 20–33% |
| Global transformer on target calls | 36–37.5% | 15–24% |
| Entropy patcher on target calls | 19–21% | 12–24% |

Global forward includes cache validation, KV operations and transformer layers. These probes do not isolate individual copies inside it. The draft wrapper ends after the proposed byte is available on the host. See profile.jsonl for intervals, stage call counts and each prompt's total time.

## Intervention

B1 computes a local-decoder proposal for each byte. The candidate first searches the latest 2,048 committed bytes for the longest matching suffix of 4–16 bytes. Ties go to the most recent occurrence. On a match, it copies a block of up to four bytes, including periodic continuations for overlaps. Otherwise it calls the original local drafter. All proposals pass through the same cached verifier. Only committed symbols enter the history. A special symbol clears it. All arms emit through the first complete non-whitespace character before switching policy.

Widths and suffix rules were fixed before timing. The six historical controls informed the choice of intervention. Twelve newly authored prompts (four each for prose, code, and Hindi) were frozen before the run. They cover a small convenience sample. They are not the larger source-separated held-out corpus specified in the project protocol.

For every prompt compare cached greedy, cached local width 4, and cached hybrid width 4. Each receives a warmup and three timed repetitions in rotating order. Check every output against the same full-prefix native greedy reference. Measure elapsed time from request/cache construction to host-visible completion, including verification and rejected work. This experiment uses a single warm process and fixed generation length. The primary effect is the change in the sum of per-prompt median completion times on the fresh set. Bootstrap whole prompts within domain for a descriptive uncertainty interval. Record first-visible latency separately.

## Suffix-copy results

All 216 warmup and timed requests across 18 prompts reproduced the reference IDs. For the 12 fresh prompts, summing the per-prompt medians gives 49.418 seconds for cached greedy, 21.942 seconds for fixed local width 4 and 20.792 seconds for hybrid width 4. The hybrid reduced time by 5.2% relative to local width 4. The stratified prompt bootstrap interval ranges from a 5.6% slowdown to a 17.4% improvement. Median per-prompt improvement was 8.6%. The six historical regression prompts were excluded from these figures.

| Fresh domain | Local width 4 (s) | Hybrid width 4 (s) | Reduction |
|---|---:|---:|---:|
| Prose | 3.053 | 2.769 | 9.3% |
| Code | 3.304 | 2.812 | 14.9% |
| Hindi | 15.585 | 15.210 | 2.4% |

On one pass over all fresh inputs the hybrid cut local proposal calls from 291 to 157. Verification rounds increased from 75 to 81. BLT accepted 112 of 158 copied proposals. Individual outcomes ranged from a 48.5% reduction on the CSS prompt to an 11.8% increase on the Hindi bus prompt. Retain the local drafter as the default. Two slow Hindi inputs disproportionately influence pooled wall time and motivated the guard diagnostic below.

## Why two short requests took seconds to start streaming

On the school and bus prompts, the length-aware patcher repeatedly detected a score within its 0.002-nat guard band. In eight consecutive calls the triggering indices were 99 and 59 respectively, already inside each original prompt. Each call executed the padded entropy reference, costing about 478–480 ms per patcher invocation. The fast prose control triggered zero times and had a median patcher time of 8.2 ms. Padded scores for the shared prefix were identical on all seven appends on both affected inputs. See guard-trace.jsonl.

We tested a separate intervention using the original local width-four drafter. On the first fallback, keep the padded reference scores and a copy of the exact input IDs. Reuse those scores only for a matching single-document prefix that still fits one native chunk. Check every new decision, including differences across the seam. A newly ambiguous suffix gets a fresh padded reference. Replacement of the saved prefix, EOS, unsupported shapes or reset take the original path. This preserves the guard margin and leaves the published M1 implementation intact.

## Guard reuse results

The targeted replay used the existing **local** width-four policy throughout. Each prompt had one warmup and three timed repetitions per guard policy, alternating order. These two outliers were selected after observing their high latency. Their gains quantify the cost of this failure mode.

| Prompt | Original → reused, complete request | First visible character | Padded calls per request |
|---|---:|---:|---:|
| Prose control | 0.691 → 0.692 s | 87 → 87 ms | 0 → 0 |
| Hindi school | 6.154 → 1.359 s | 2,086 → 660 ms | 11 → 1 |
| Hindi bus | 6.977 → 1.502 s | 2,165 → 681 ms | 12 → 1 |

All 24 requests matched native greedy output. All 21 separate boundary comparisons agreed with the fully padded native patcher, including speculative replacement, a forced newly ambiguous suffix, truncation, EOS and reset. The new ambiguous position triggered a fresh reference on every fixture. The largest absolute score difference across those comparisons was 0.00000763 nat. The two affected prompts still pay the first padded pass.

**Decision.** Advance guarded prefix reuse to the larger workload. Keep the local width-four drafter as its comparator. Track guard incidence and p95 first-visible latency across documents and scripts before setting a serving default. This study leaves optimized BPE, concurrent serving, and the larger protocol's decision gate open.

## Reproduction

Use the pinned T4 environment from the global-patch-cache experiment. CFG points to the T4 M1 configuration file. From the blt-baseline directory:

```sh
EXP=experiments/verified-suffix-drafting
B1=experiments/b1-fixed-width
CACHE=experiments/global-patch-cache
ENTROPY=experiments/incremental-cache
RUN_DIR=$(mktemp -d)
patch -o "$RUN_DIR/visible_first.py" "$B1/stream/visible_first.py" < "$EXP/block_proposer.patch"
PYTHONPATH=src python "$EXP/stage_profile.py" --config "$CFG" --stream "$B1/stream" --cache "$CACHE" --entropy "$ENTROPY" --b1 "$B1"
PYTHONPATH=src python "$EXP/compare_suffix.py" --config "$CFG" --stream "$RUN_DIR" --cache "$CACHE" --entropy "$ENTROPY" --b1 "$B1" --fresh "$EXP/fresh.json"
python "$EXP/summarize_suffix.py"
```

Raw measurement rows are the JSON records following the OBS prefix. The block proposer patch leaves the historical B1 script and its recorded digest intact.

For the guard follow-up use the same environment and the original visible-first harness.

```sh
PYTHONPATH=src python "$EXP/inspect_guard.py" --config "$CFG" --cache "$CACHE" --entropy "$ENTROPY" --fresh "$EXP/fresh.json"
PYTHONPATH=src python "$EXP/check_guarded.py" --config "$CFG" --cache "$CACHE" --entropy "$ENTROPY" --stream "$B1/stream" --fresh "$EXP/fresh.json"
```

Run `python "$EXP/summarize_guard.py"` to verify guard-reuse.jsonl and recompute the table.
