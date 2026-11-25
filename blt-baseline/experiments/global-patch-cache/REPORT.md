# Global patch KV reuse on BLT-1B

25 November 2026. Single Tesla T4, batch one, greedy generation, 32 new model symbols. This is a diagnostic implementation and a six-prompt smoke test.

## Design

Each request holds the global transformer's post-RoPE keys and values, global outputs, input patch vectors and document markers. On the next target call it compares the old and new input rows, reuses their identical leading span and recomputes the suffix using absolute patch positions and a bottom-right causal mask. Exact input comparisons catch the previously observed fp16 changes in seemingly closed patches. On multi-document inputs the block-causal configuration replays the full global pass with the native document mask. Comparisons, allocations and concatenations are included in timing. An exact input match permits causal reuse mathematically, while the change in kernel shapes can still move fp16 logits.

The request owns the global attention adapters and shares pretrained weights. Greedy and verification use the same replacement global module and the existing B1 commit path. Speculative state can be discarded by restoring the previous snapshot or by presenting a corrected prefix and retaining only the matching global inputs. The probe exercises both routes. The local encoder and decoder still process whole prefixes. The entropy pilot handles one-byte appends incrementally and re-prefills on replacements and larger extensions. Measurements cover sequential execution on one GPU.

## Correctness checks

The full-prefix M1 target is the oracle. The probe checks patch lengths, next greedy byte and finite cached logits on ordinary append, four-symbol speculation, corrected suffix, explicit rollback and replay, and EOS. It also runs two interleaved global-cache requests, and compares 32-symbol outputs for widths 1, 4 and 8. The timing smoke checks every output against native greedy before admitting a sample.

## Timing method

Use the three original short prompts and three longer B1 regression prompts. All four arms use incremental entropy. The first arm runs ordinary global attention and the other three use the new global cache. The visible-first B1 harness takes ordinary target steps until a complete non-whitespace character is ready at the host. Each prompt/arm gets a warmup and three rotated timed repetitions. Tables sum per-request adapter setup and the B1 timer, including prompt encoding, and report medians. B1 synchronizes before verification for diagnostics. Its fixed 32-symbol cap matches the existing regression fixture. These controls do not measure loaded serving or tail latency. Prompt selection and the single GPU limit generalization.

## Results

All 72 traced transitions agreed on greedy byte and patch lengths, including six forced branches that each added global patches, six direct replacements, six snapshot replays and three EOS cases. The cache reused at least one patch on 66 transitions. Ten interleaved request steps and all nine 32-symbol generation checks passed. The largest absolute next-logit difference was 0.01953125 on a prose append with a 4.3515625 reference top-two margin. The smallest observed reference margin was 0.015625. Exact greedy bytes on these controls do not certify exact logits or sampling equivalence.

Median seconds per 32-symbol request, including adapter setup. The four arms matched reference output across all 96 executions, including warmups.

| Prompt | Entropy-only greedy | Entropy + global greedy | Same caches, width 4 | Same caches, width 8 |
|---|---:|---:|---:|---:|
| Short prose | 1.329 | 1.344 | 0.890 | 0.883 |
| Short Python | 1.328 | 1.341 | 0.700 | 0.650 |
| Short Hindi | 1.327 | 1.343 | 0.782 | 0.920 |
| Longer prose | 1.405 | 1.404 | 1.004 | 0.885 |
| Longer Python | 1.351 | 1.363 | 0.906 | 0.838 |
| Longer Hindi | 1.480 | 1.404 | 0.957 | 0.922 |

Width 4 took 28–48% less time than the corresponding global-cached greedy medians. On short Hindi, width 8 accepted 24 of 37 proposals versus 22 of 24 at width 4 and took longer. On short Python all proposals were accepted at both widths and width 8 finished sooner. On longer Python the first visible character took about 388 ms with each global-cached policy because this completion starts with spaces. Median first-visible time for width 4 was within 3.1 ms of cached greedy on all six prompts. Three timed repetitions cannot establish p95.

The global cache alone was approximately flat or slower on five prompts and improved the longer Hindi control by about 5%. Profile prefix comparison, suffix recomputation, KV concatenation, and local forward work before replacing the correctness-first implementation. The block-decoding gains apply to these partially cached, sequential, warm requests. The held-out evaluation, fully incremental local paths and quality-matched BPE comparison remain open.

## Reproduce

From blt-baseline with the pinned environment and installed upstream source, set CFG to the absolute path of the T4 length-aware JSON configuration. Run each command in a fresh process. Keep lines prefixed by OBS and strip the prefix to reproduce the corresponding JSONL file.

```sh
python experiments/global-patch-cache/check_global.py --config "$CFG" --b1 experiments/b1-fixed-width
python experiments/global-patch-cache/smoke.py --config "$CFG" --stream experiments/b1-fixed-width/stream --entropy-probe experiments/incremental-cache
python experiments/global-patch-cache/smoke.py --config "$CFG" --stream experiments/b1-fixed-width/stream --entropy-probe experiments/incremental-cache --longer-prompts experiments/b1-fixed-width
python experiments/global-patch-cache/summarize.py
```
