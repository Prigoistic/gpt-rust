# Why the width-eight decoder slows on longer prompts

The largest measured stage on the T4 was local proposal generation. The target verifies several proposals per pass, but the drafter still generates each tentative byte serially. For every proposal its nine-layer local decoder processes every byte position in the current prefix and uses only the final logit row. The global target cache and the frozen patch latents do not cache those per-byte local decoder states.

## Measured work

All eight English prose development documents produced 128 output bytes. Each column sums four requests on the instrumented pass. Percentages in the bypass rows use separate uninstrumented, rotated timing runs and paired per-document medians.

| Width-eight path | Short prose | Long prose |
|---|---:|---:|
| Input prompt lengths, bytes | 128–149 | 576–663 |
| Proposed bytes across four requests | 620 | 582 |
| Mean input positions processed per proposal | 204 | 687 |
| Sum of local draft decoder input positions | 126,640 | 400,030 |
| Wall time of the instrumented requests | 16.84 s | 25.46 s |
| Draft generation, inclusive | 9.39 s | 13.21 s |
| Local decoder within draft generation | 6.17 s | 10.13 s |
| Cached target model | 3.01 s | 3.86 s |
| Target entropy patcher | 2.03 s | 3.82 s |
| Full-prefix numerical rechecks | 2.30 s | 4.48 s |
| End-to-end saving when replaying only draft decoder output | 36.8% | 42.1% |
| End-to-end saving when replaying all draft proposals | 54.8% | 51.8% |

Long prose took fewer proposal calls and processed 3.16 times as many draft positions. The local decoder accounted for about 40% of the long-request wall time and 77% of the proposal interval. Cached target calls fell from 512 for greedy to 80 for width eight on the same four long prompts. Relative to the short group, long requests also spent 1.78 s more in target entropy patching and 2.17 s more in numerical rechecks. Those costs help explain why draft optimization alone leaves a substantial residual.

## Matched intervention

On the long group, the summed median request times were 25.51 s with live proposals, 14.76 s with only the local decoder bypassed, and 12.30 s with the full proposal function bypassed. These controls supplied each arm with the exact proposals recorded on that prompt and retained device argmax synchronization. The verifier processed the same rounds, rejected the same suffixes, made the same reference calls and returned the same IDs. All 96 tracing and timing requests matched the full-prefix oracle. Replay quantifies removable latency for this execution path and requires the recorded answers.

The T4 intervals measure elapsed time between CUDA events on the request stream. They include gaps between kernels. The measurements do not distinguish memory-bandwidth limits from compute or host launch stalls inside a layer. The length bands contain different documents. The live same-document control below tests the role of decoder input length directly.

## Live same-document length control

A diagnostic variant sent only the last 128 byte positions to the draft decoder and its cross-attention query mask. The local encoder still saw the full prefix, the drafter retained its frozen global latents, and the target saw the full context. Every proposal was computed online. All 64 requests matched their native oracle. All eight documents completed faster by their paired median.

| Width-eight proposal decoder | Short prose | Long prose |
|---|---:|---:|
| Full query prefix, sum of document medians | 16.75 s | 25.89 s |
| Last 128 query positions | 15.09 s | 21.41 s |
| Live completion-time reduction | **9.9%** | **17.3%** |
| Full-prefix proposal acceptance | 69.8% | 74.7% |
| Windowed proposal acceptance | 75.6% | 66.6% |

On long prose, the windowed drafter needed 82 verification rounds versus 75 and still finished faster. This directly supports repeated local prefix computation as a bottleneck. The live saving includes the changed query mask, proposals, acceptance and resulting verifier work. The fixed-trace replay above isolates the decoder component separately. The first visible character is produced before speculative drafting begins; startup latency has a separate critical path.

Retain the validated full-context verifier. The next bounded experiment is the live draft-window control on all 24 development prompts, covering Hindi and Python, both output caps, parity and visible-character latency. These eight prose documents establish a mechanism and give a useful implementation lead. They cannot establish a serving default or explain the entire cross-model gap to Qwen/vLLM. If the approximate window loses too much acceptance on other domains, test reusing local decoder state within a speculative round, where the global patch latents are fixed. Cross-round reuse requires explicit invalidation when those latents or committed inputs change.

The [protocol](PROTOCOL.md) specifies the controls. The [summary](summary.json) contains per-document live timings and inclusive stage measurements. Recompute it with `python3 summarize.py requests.jsonl.gz ../phase-a-development/repair.jsonl --window window.jsonl.gz`.
