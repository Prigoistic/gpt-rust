# Phase A development decision

Run on the pinned T4 environments and frozen manifest from phase-a-hardware. Use 24 development IDs, four per domain/length cell, and cap generation at 32 or 128 symbols or the first committed EOS. Use the same visible-first emission and cached target for all arms. Sealed IDs are excluded from model calls.

1. Shuffle document order with seed 42. Compute full-prefix M1 greedy oracle IDs for each prompt, trimming at EOS. Check widths 1, 4 and 8 with guard reuse, plus width 4 with the original guard, at both caps. Halt on the first differing byte. Reproduce failures on the identical byte history and compare cached logits with a recomputed target on the full verifier input and the single exact prefix. Check native padded boundaries as a separate control.
2. If parity passes, rotate original and reused guards at width 4 over three measured repetitions after warmup. Keep reuse when summed paired-cell median time falls, first-visible p95 stays within 10% and summed no-hit time stays within 5%. Report fallback incidence and no-visible requests. If no no-hit sample exists, retain original pending a control.
3. Compare widths under the retained guard in rotated order; one warmup and three timed repetitions per prompt/cap/width. Use host-visible completion time, including request setup. Choose the fastest width that saves at least 10% relative to greedy and stays within 10% on first-visible p95 with equal no-visible counts. Report stratified document bootstrap uncertainty. This selects a development candidate. The independent 48-document run is required to confirm it.
4. Keep raw records and failure fixtures even if a policy fails. A modified verifier requires a new experiment version and fresh correctness checks before any timing conclusion.

Execute development.py from the phase-a-hardware replay root with its native environment and PYTHONPATH pointing to blt-baseline/src. Supply a new output directory. Run summarize.py on the resulting requests.jsonl after a completed matrix.

## Replay the numerical repair

Work from the hardware replay root containing `blt-config.json`, `manifest.json`, `workload.jsonl`, the `blt-baseline` checkout and the EOS-aware `stream-checked/visible_first.py`. For a fresh setup, follow the [hardware replay](../phase-a-hardware/REPLAY.md) and use `stream-checked` as the patched stream directory. Point `EXP` at a fresh working copy of this experiment's Python files and patch. Use the locked native Python environment with `blt-baseline/src` on PYTHONPATH.

```sh
"$BLT_PY" "$EXP/development.py" original
# The original path intentionally stops at its first parity failure.
"$BLT_PY" "$EXP/diagnose.py" original/requests.jsonl
mkdir "$EXP/repair-stream"
patch -o "$EXP/repair-stream/visible_repair.py" stream-checked/visible_first.py < "$EXP/reference-selection.patch"
"$BLT_PY" "$EXP/repair.py" original/requests.jsonl repaired-parity.jsonl
"$BLT_PY" "$EXP/development.py" repaired-timing --repair-screen repaired-parity.jsonl
"$BLT_PY" "$EXP/summarize.py" repaired-timing/requests.jsonl
```

The repair checks the first failure first, then previously tested controls, then the remaining development documents in sorted order. The 11 available native oracle continuations are reused by prompt ID. The other 13 require fresh full-prefix generation. Only a complete byte-exact repair screen admits the timing harness. The 0.0625 logit margin is fixed throughout the repair trial. Record how many decisions are rechecked and how many change. A match on this development sample is an empirical result for this configuration.
