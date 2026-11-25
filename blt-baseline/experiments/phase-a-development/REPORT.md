# Phase A development parity on one T4

The original cached decoder failed the pre-timing gate on the eleventh development document. The first ten documents passed all eight checks each. The next check, cached greedy at a 128-symbol cap, changed the first Hindi character after a 48-symbol matching prefix. The 48 evaluation documents remain sealed.

## First divergence

The failing request is `hindi-long-01`. At generated symbol 49, both paths had already emitted the first two UTF-8 bytes `E0 A4`. The reference completed ज with byte `9C` (symbol 160). The cached decoder completed औ with byte `94` (symbol 152). This is a user-visible difference.

| Target on the same prefix | Logit for 160 | Logit for 152 | Greedy ID |
|---|---:|---:|---:|
| Cached global transformer | 14.109375 | 14.109375 | 152 |
| Recomputed global transformer with the same patch lengths | 14.1171875 | 14.1015625 | 160 |
| Full-prefix M1 reference | 14.1171875 | 14.1015625 | 160 |

An independent replay reproduced the full 128-symbol cached output. Both the length-aware and padded entropy patchers produced identical patch lengths on the failing prefix. Recomputing the global transformer on the same input and boundaries reproduced the entire reference logit vector exactly. The largest cached logit change was 0.015625. The cache closed the gap between the top two scores, and PyTorch argmax returned the lower ID on the tie. Width one has no draft or speculative suffix here. The trace identifies the global-cache execution path as the source of this decision change. It does not isolate an individual layer or kernel.

## Repair under test

On targets whose two largest cached logits differ by at most 0.0625, recompute the next-symbol decision using the uncached model on the exact prefix for that position. Each questioned position in a speculative block gets its own prefix. The temporary replay leaves request-local state alone. Apply the same rule to the first byte, greedy startup, proposals and the bonus prediction. The margin is a development parameter and has no formal error bound. The original 0.002-nat entropy guard is a separate test on a different quantity.

The original run contains 11 full-prefix oracles, 80 passing cached requests, and one failing cached request. No timed guard or width comparisons were admitted. The six-document calibration in the hardware report remains a pilot. Hardware, checkpoints and dataset revisions are unchanged from the [hardware baseline](../phase-a-hardware/REPORT.md).

## Repaired parity

All 192 repaired requests matched their full-prefix oracles across 24 documents, two output caps and four width/guard combinations. The selector rechecked 247 positions and changed 13 tentative decisions across five documents. These counts include repeated requests at different caps and tentative positions in verifier blocks. They are not counts of unique changed user-visible bytes. The repair therefore affects English prose and Python code as well as Hindi.

The independent checker recomputes identity from recorded symbol arrays and checks the original first divergence against the saved fixture. Run `python verify_parity.py requests.jsonl repair.jsonl ../phase-a-hardware/manifest.json parity-fixture.json` to reproduce parity-summary.json.

## Guard and width decisions

At width four, entropy-score reuse took 60.3% of the original guard's aggregate time. Its first-visible p95 ratio was 1.011. The aggregate no-fallback ratio was 1.0003. The prespecified rule selected **reuse** for the width sweep.

| Verified width | Median 32-byte completion | Median 128-byte completion | First-visible p95 | Delivered bytes/s | Paired time sum |
|---:|---:|---:|---:|---:|---:|
| 1 | 1.604 s | 6.552 s | 626.6 ms | 19.01 | 202.04 s |
| 4 | 1.315 s | 4.863 s | 626.7 ms | 25.81 | 148.70 s |
| 8 | 1.170 s | 4.769 s | 627.1 ms | 26.37 | 145.53 s |

Each completion column is the median across 24 documents after taking the median of three timed requests per prompt and cap. The paired time sum adds the 48 per-cell medians. First-visible p95 pools 144 timed requests per arm, includes request-adapter setup and counts the first complete nonwhitespace UTF-8 character. Every measured arm delivered visible output. Rates use total payload bytes divided by total single-request execution time. All caps in the width sweep yielded the requested number of bytes.

The development rule selected **width 8**. Its aggregate completion saving against cached greedy was **28.0%**. A document bootstrap stratified by domain and input-length band gave a 95% interval of 25.0% to 31.2% for this selected width. The interval conditions on the choice and does not adjust for width selection. The 720 measured comparisons (288 guard and 432 width), plus 144 width warmups, matched full-prefix IDs. These timings cover single-request, in-process execution on one T4.

Width eight saved 2.1% against width four on the aggregate measure. An exploratory paired document bootstrap placed that difference between a 0.5% slowdown and a 4.5% saving. The evidence for moving beyond byte-at-a-time execution is stronger than the evidence for preferring eight over four.

## Frozen candidate for evaluation

Use visible-first emission, width 8, the reuse entropy guard and full-prefix arbitration at a target margin of 0.0625. Evaluate against full-prefix reference IDs and cached greedy on the 48 held-out documents. Compare delivered-byte latency to the pinned Qwen/vLLM baseline on those same documents. A quality-matched serving claim also needs task quality, load and a common latency SLO.

Run `python summarize.py timing.jsonl.gz` to reproduce summary.json. The archive includes the original IDs, measured times, per-round proposal counts and decisions. The [protocol](PROTOCOL.md) defines the selection thresholds.
