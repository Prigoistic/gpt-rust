# Phase A hardware baseline · 26 November 2026

## Two engines on one Azure T4

We rebuilt native BLT and brought up the Qwen2.5-1.5B base checkpoint through vLLM on the same 16 GiB T4. Both ran in separate Python 3.12.3 environments. The old BLT environment imported dependencies from another project's site-packages. The fresh environment installs its own CUDA libraries. Both new dependency sets passed the package compatibility check. Reinstalling from the saved locks into two additional empty environments reproduced both package lists byte for byte. The recorded OS is Ubuntu 24.04.4 LTS, kernel 7.0.0-1014-azure and NVIDIA driver 595.91.07.

| | BLT-1B | Qwen2.5-1.5B base |
|---|---|---|
| Weights | Main 8134b32f0b1d25d1248c30e8c7bdfd442d3bb380, entropy f2aae511e44e2086b1204bc4ddec6ac6c9651332 | Weights and tokenizer 8faed761d45a263340a0528343f099c05c9a4323 |
| Runtime | Native upstream 9774ed4fcc78313f9f218295f3d7e4decdadf2ae, PyTorch 2.10.0+cu128, xFormers 0.0.35 | vLLM 0.8.5.post1 V0, PyTorch 2.6.0+cu124, xFormers 0.0.29.post2, CUDA graphs |
| Arithmetic | FP16 main, FP32 entropy, no weight quantization, TF32 disabled | FP16 weights, automatic KV dtype following model precision, no quantization |
| Context and admission | 4096 model positions, single in-process request | 4096 model positions, loopback HTTP, FCFS, engine maximum eight sequences |
| Decoding | Greedy. Padded full-prefix reference and incremental entropy plus global KV. Width four/eight use the frozen local drafter and target verification. | Greedy, no chat template, single GPU, continuous batching; chunked prefill off. |

BLT uses entropy patching with cutoff 1.335442066192627, no monotonicity condition, secondary cutoff or maximum patch length. The optimized path preserves the 0.002-nat guard. The allocator and local encoder/decoder still have optimization headroom. blt-results.jsonl includes patch-length histograms at prefill. Read REPLAY.md for exact commands, artifact IDs and effective settings.

## Reproduction

All twelve 32-symbol padded reference generations matched the earlier M1 greedy IDs. All 48 guarded width-four requests (one warmup and three timed per prompt) matched the clean native reference. All 48 isolated patch checks matched for prefill, a tentative suffix, replacement and EOS. The twelve padded requests took 229.16 seconds in total; the sum of the twelve optimized per-prompt medians was 11.06 seconds. These measure different execution policies for the same model. The padded arm has one sample per prompt and includes first-use costs.

## Tokenized serving

Twelve archived prompts span 93–210 UTF-8 bytes and 17–76 Qwen token IDs. All 144 measured Qwen requests hit the 32-BPE-token cap and returned 78–169 UTF-8 bytes. For each prompt output text matched its warmup at every tested concurrency. Native regression outputs each contained 32 payload bytes. Direct comparisons of capped request times would reward shorter outputs.

| Client concurrency | Requests/s | Delivered UTF-8 bytes/s | Request p95 |
|---:|---:|---:|---:|
| 1 | 2.24 | 263 | 458 ms |
| 2 | 4.32 | 508 | 470 ms |
| 4 | 8.23 | 967 | 501 ms |
| 8 | 12.07 | 1,418 | 507 ms |

Three short closed-loop waves per concurrency, twelve requests per wave. p95 is the empirical nearest-rank statistic over 36 requests. The interval begins at HTTP submission from a client worker. The wave denominator includes fill and drain. Model server readiness took 31.05 seconds. The engine reported 2.91 GiB of model weights and 10.01 GiB reserved for its KV cache. BLT peak PyTorch allocation across warm optimized regression requests ranged from 9,091 to 9,465 MiB; allocator peak and KV reservation measure different quantities. No sustained-load SLO has been established. The benchmark closed its server; its engine logged an NCCL process-group cleanup warning on exit.

## Development calibration at a common delivered length

We froze 72 document-disjoint inputs across English Wikipedia, Hindi Wikipedia and CPython source, with two input-byte bands. The split contains 24 development and 48 evaluation documents. All 72 prompt digests matched when regenerated independently from immutable source files. Each cell contributed its first development document to calibration. The 48 evaluation prompts have no model results in this run.

| System | Time to 32 bytes | Time to 128 bytes |
|---|---:|---:|
| Qwen/vLLM | 0.162 s | 0.480 s |
| BLT cached greedy | 1.714 s | 6.456 s |
| BLT local width 4 | 1.351 s | 4.412 s |
| BLT local width 8 | 1.151 s | 3.997 s |

Median first visible character arrived at 48 ms through vLLM and 159 ms for BLT width eight. Values are medians across the six 128-cap requests per system, concurrency one. For vLLM we used the second of two passes and timestamped SSE text chunks. For BLT we measured host-visible byte commits including request-adapter setup. The byte threshold can land inside a vLLM chunk or a verified BLT block. Milestones normalize delivered quantity. Models generate different content and the serving interfaces differ.

All 36 BLT calibration runs agreed with cached greedy on generated IDs and with their shorter-cap prefix. All reached the cap. A CPU regression forces EOS before visible output, inside a proposal, as a correction and after a rejected proposal. The measured widths 1, 4 and 8 at both caps took 125.1 seconds total for six inputs. Linear extrapolation gives about 33 minutes of request execution for the 24-document, four-pass development matrix with these three widths. Allow extra time for model startup, original-guard comparisons, correctness checks and workload variation. Width selection requires that development matrix before evaluating a locked candidate.

## Identical-continuation scoring check

The six development documents supplied 287 reference UTF-8 bytes. Every scored prefix and continuation matched between models by SHA-256. Using total negative log likelihood divided by total bytes, BLT scored 0.617 bits/byte and Qwen 0.737 bits/byte. This measures conditional likelihood on six short excerpts from Wikipedia and CPython. Qwen uses its canonical tokenization. Neither independent task quality nor training-data separation was established. No matched-quality speed or cost claim follows from this score.

## Phase A decision

The clean BLT replay and the mature-engine hardware baseline are established for these configurations. On all six calibration documents Qwen delivered the first 32 bytes sooner than even BLT width eight. Width eight can advance as a development candidate. The complete development matrix, sealed evaluation, whole-answer quality tests and native BLT load test through the planned control plane are still open. Keep the sealed split untouched until the guard and width policy is frozen. Phase A remains open.

The verified source manifest, raw observations, summarized metrics, effective engine logs and environment locks accompany this report. Run `python summarize.py` to reproduce summary.json. The final T4 observation showed zero GPU memory in use.
