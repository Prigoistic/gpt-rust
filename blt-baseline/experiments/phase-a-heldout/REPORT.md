# Held-out evaluation of verified width-eight BLT decoding

The frozen width-eight policy reduced aggregate completion time by **25.3%** against cached greedy BLT on 48 held-out documents on one Azure T4. The paired 95% document-bootstrap interval was **23.2–27.2%**. All **768** optimized requests, including 192 warmups, matched their full-prefix reference symbol for symbol. Width eight was faster on 45 of 48 documents when summing the two output-cap medians for each document.

## Native BLT

| Single-request metric | Cached greedy | Verified width 8 |
|---|---:|---:|
| Median completion, 32-byte cap | 1.752 s | 1.270 s |
| Median completion, 128-byte cap | 6.795 s | 4.886 s |
| First complete nonwhitespace character, p95 | 776.6 ms | 775.7 ms |
| Delivered payload bytes/s | 18.27 | 24.45 |
| Sum of paired median request times | 420.18 s | 313.98 s |

Both arms used the same model, cache, entropy guard, and 0.0625 logit margin. Width eight committed the first visible character using greedy target steps before switching to block verification. In the 288 timed width-eight requests, full-prefix arbitration rechecked 333 tentative positions and changed 18 selections. These counts include speculative positions and repeated runs. Peak allocated memory was 9.32 GiB for both arms. All requests produced visible output.

For completion, take the median of three runs per prompt, width and cap. Sum those medians for the aggregate comparison. First-visible p95 pools measured requests across caps and includes request setup. Bootstrap resampling preserves the six language/domain and length groups and keeps both caps and widths paired for each document. The locked decision required exact output, at least 10% aggregate time reduction and at most 10% first-visible p95 regression with equal coverage. All three gates passed.

| Input | Short prompts, time saved | Long prompts, time saved |
|---|---:|---:|
| English prose | 37.8% | 5.7% |
| Hindi prose | 41.4% | 15.1% |
| Python | 46.4% | 19.9% |

Each cell contains eight documents. Long English prose gives the smallest gain. In the first measured 128-cap pass, the drafter accepted 71.2% of proposed symbols on long prose and 72.2% on short prose. Acceptance alone gives little separation here. A next profiling run should split wall time among local draft work, target verification and full-prefix rechecks across prompt lengths, using development inputs to tune changes.

## Delivered-byte comparison with Qwen

| Median time from request to delivery | Cached greedy BLT | Width-eight BLT | Qwen2.5-1.5B / vLLM |
|---|---:|---:|---:|
| 32 payload bytes | 1.752 s | 1.351 s | 0.162 s |
| 128 payload bytes | 6.776 s | 4.866 s | 0.460 s |

The table uses the 47 documents where all three systems reached the byte milestone during a long generation. The earlier table reports separate capped BLT requests on all 48, so its 32-byte values measure a different event. On the remaining document, `python-long-09`, Qwen stopped after two bytes. Qwen reached each milestone sooner on all 47 paired documents. Across those documents the median paired BLT/Qwen latency ratio was 7.98 at 32 bytes and 8.42 at 128 bytes. Qwen produced identical text across warmup and measurement for all 48 prompts.

Qwen used one measured streaming pass after warmup and a cap of 128 BPE tokens. BLT used three measured in-process passes with 128-symbol caps. Milestones are timestamps of the first commit or SSE chunk crossing the byte boundary. Model outputs differ. This comparison addresses single-request delivery latency. Task-quality matching, concurrent BLT serving and latency under load remain open.

## Reproduction

The [protocol](PROTOCOL.md) specifies the frozen inputs, decisions and replay commands. The [hardware baseline](../phase-a-hardware/REPORT.md) gives checkpoint revisions, patch settings and software versions. The runtime decoder reconstructed from the repository matched the executed source byte for byte. The host vLLM harness and archived source had identical Python syntax trees despite a formatting difference. See [runtime hashes](runtime.txt), [integrity checks](integrity.txt) and [machine-readable results](summary.json).
