# Diagnosing width-eight decoding on the T4

Use all eight English prose prompts from the frozen development split, four per length band. Generate 128 symbols with fresh request state on each pass. Use the checkpoint, guarded entropy reuse, global cache, 0.0625 logit arbitration and visible-first policy from the held-out experiment. Check every output against the previously archived full-prefix oracle.

On each document, capture the live drafter's input lengths and proposed symbols. Profile the live width-one and width-eight paths using the existing single-stream CUDA event timer. Intervals include work and idle gaps between events. The draft and target totals contain nested operations. Summing parents with their children double-counts time.

Measure three additional arms without event instrumentation. Rotate their order over three repetitions on each document. Preserve real target and reference calls, commit behavior, accepted and rejected proposals, argmax synchronization and output IDs.

- **Live** computes each proposal and checks it against the recording.
- **Replay decoder** computes draft embeddings, local encoder and masks normally. At the draft local decoder alone, return a prebuilt device tensor whose argmax is the recorded proposal. Target decoder calls still execute.
- **Replay draft** retrieves the recorded symbol through a device tensor and argmax instead of computing the local proposal. The target still executes normally.

These interventions need foreknowledge of the live proposal sequence. Their time savings estimate removable work on the fixed path. For each document compare median wall times, then sum the four document medians within each band. The code validates the recorded input length and proposal symbol at every step in the measured arms and checks the per-round acceptance and output IDs. The offline summary verifies request coverage and reference and entropy fallback counts.

## Replay

Start at the [Phase A hardware replay root](../phase-a-hardware/REPLAY.md). Prepare the patched width-eight runner as in the [development protocol](../phase-a-development/PROTOCOL.md). With EXP set to the repository's experiments directory, use a fresh output directory.

```sh
mkdir trace
cp "$EXP/phase-a-bottleneck/bottleneck.py" "$EXP/phase-a-bottleneck/run.sh" "$EXP/verified-suffix-drafting/stage_profile.py" trace/
sh trace/run.sh trace "$DEVELOPMENT" "$EXP/phase-a-development/repair.jsonl"
python3 "$EXP/phase-a-bottleneck/summarize.py" trace/requests.jsonl "$EXP/phase-a-development/repair.jsonl"
```

DEVELOPMENT contains development.py, repair.py and its repair-stream/visible_repair.py. The runtime must expose the same incremental-cache, global-patch-cache and verified-suffix-drafting imports as the development runner.

## Live decoder-length intervention

After inspecting the first stage trace, choose one fixed 128-byte-position window as a diagnostic. Use the same eight development prompts and 128-symbol cap. Run the full proposer and windowed proposer in alternating order, with one warmup and three measured repetitions per arm. The local encoder still sees the full prefix. The draft local decoder sees the last 128 query rows, their corresponding global patch IDs and the same frozen global patch latents. This changes the approximate proposal distribution. Keep target verification, EOS handling, acceptance rules and numerical arbitration identical. Check every returned symbol against the full-prefix oracle. Compare live wall time and acceptance against the full proposer; a replay tape is unnecessary for this control.

```sh
cp "$EXP/phase-a-bottleneck/window_control.py" "$EXP/phase-a-bottleneck/run-window.sh" "$EXP/phase-a-bottleneck/draft-window.patch" trace/
sh trace/run-window.sh trace "$DEVELOPMENT" "$EXP/phase-a-development/repair.jsonl"
python3 "$EXP/phase-a-bottleneck/summarize.py" trace/requests.jsonl "$EXP/phase-a-development/repair.jsonl" --window trace/window.jsonl
```
