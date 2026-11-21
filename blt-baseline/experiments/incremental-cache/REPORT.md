# Incremental entropy and global patch-state probes

## Complete-request latency

The released BLT-1B ran on one Azure Tesla T4 with the M1 configuration. The intervention cached only the entropy transformer's per-layer keys/values and past entropy scores. The main BLT encoder, global model and decoder still processed each complete prefix. Times include prompt encoding, all 32 greedy output steps and output accounting. Each shape had one warmup and five timed repetitions per policy, with alternating order. The long input is repeated English prose.

| Prompt | Input bytes | M1 median seconds | Incremental median seconds | Median paired speedup |
|---|---:|---:|---:|---:|
| Prose | 74 | 1.402 | 1.340 | 1.046× |
| Python | 74 | 1.399 | 1.340 | 1.045× |
| Long prose | 976 | 3.466 | 1.682 | 2.062× |

All output IDs matched in the 36 executions including warmups. The original threshold guard remained active. No measured request triggered its padded fallback. The 14-layer fp32 entropy model retains keys/values for the preceding 511 positions, uses the native RoPE position, and starts a new attention history after EOS and at native chunk resets. Native prefill and single-query SDPA decode were compared to M1 at seven consecutive prefix lengths starting at 31, 510 and 8190, plus three suffix replacements. Exact patch lengths passed on all 21 consecutive-prefix comparisons. Maximum absolute entropy difference across those cases was 0.0000155 nat (predeclared absolute and relative tolerance 0.0001). The longest fixture places EOS at zero-based index 8192. It checks the chunk reset on that symbol and the document reset on the following symbol. The shorter fixtures exercise EOS without a chunk reset.

This single-request prototype temporarily attaches per-layer state to a privately owned entropy model and re-prefills on prefix replacement. It copies history, checks prefix equality and uses host synchronization. Its timings include that overhead. Admission to a shared request scheduler requires explicit per-request cache ownership. These results cover three control prompts, batch one and fixed-length greedy decoding. No standard task score, service p95, TTFT gain or BPE comparison was measured.

## Reproduce

Run the two scripts separately in the established M1 environment with its pinned upstream source and weights. Pass `--config` pointing to the T4 length-aware configuration. Capture stdout lines beginning with `OBS ` and remove that prefix to obtain each JSONL artifact. Run `python3 summarize.py` to check output IDs and recompute tables from the archived observations. See [research and decision order](RESEARCH.md).

## Reusing global patch inputs

A separate full-model probe captured the input embeddings and document markers at the global transformer's entry. For every pair, it compared the leading patches whose lengths agreed and whose cumulative end lay inside the shared byte/BOS prefix. Over 48 greedy appends it examined 1,191 such rows. Eighteen rows changed in one transition. Over six forced four-symbol draft replacements, it examined 149 rows. Thirty-three rows changed across two transitions. The largest absolute difference was 0.0001220703125 in both tests. The document markers matched throughout. The counts include repeated observations of the same positions across steps.

Matching boundaries alone therefore cannot establish bitwise equality of cached inputs for this fp16 implementation. The observations are consistent with shape-dependent numerical differences. They do not isolate the responsible kernel or imply semantic instability. Before admitting a persistent global KV cache, compare cached and reference logits and greedy choices on boundary transitions and investigate low-margin cases. Preserve open-patch replacement and rollback as explicit operations.

## Intervention on the three changed transitions

A fresh T4 process reproduced all 54 structural observations. For the three transitions with numerical drift, a forward pre-hook substituted the old values of the shared, structurally closed input rows while retaining the current tail and marker IDs. The model then recomputed its global and decoder layers. All three greedy IDs matched. Maximum next-logit change was 0.015625. The closest reference decision had a top-two margin of 0.015625 and a maximum logit change of 0.0078125. This establishes a concrete regression fixture for cached verification. A true multi-step KV cache can accumulate different errors.

The measured scripts are `probe.py`, `patch_state.py`, and `patch_input_reuse.py`. The latter repeats the second probe with the input substitution. The [recomputed summary](summary.json) is derived from [entropy events](entropy.jsonl), [patch observations](patch-state.jsonl), and [substitution events](patch-input-reuse.jsonl).
