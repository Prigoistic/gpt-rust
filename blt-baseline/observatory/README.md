# BLT Lab

Start from the repository root with Python 3.12 or later. The viewer uses
the standard library and binds to [localhost](http://127.0.0.1:8777).

```sh
python3 blt-baseline/observatory/serve.py
```

## Record an experiment

Use a fresh directory in `blt-baseline/runs/` or `runs/` for every trial.
The A6 launcher can keep writing to `result/` at the project root. Preserve that
directory under a unique run name before reusing the path. The **Runs** tab
scans these trees every two seconds, including files written while the server
was down. Select a run to pin it or leave **Follow latest** selected. Deleting a
directory removes the entry. Add external output trees with repeated
`--root /path/to/results` options. Watch trusted, experiment-only trees.

For commands without a standard output directory, use the wrapper. This
example verifies saved evidence without using a GPU.

```sh
python3 blt-baseline/observatory/run.py evidence-check python3 blt-baseline/scripts/verify_a6.py
```

The wrapper creates a UTC-stamped folder, sets `BLT_RUN_DIR`, and substitutes
`{run}` in arguments. Pass e.g. `--out '{run}/timing.jsonl'` to a writer that
takes a file. It records status and elapsed process time in `run.json` and
passes through the command's exit code. A hard kill can leave RUNNING behind.
Command output stays on the terminal. Runtime includes setup and teardown.

## Files the viewer recognizes

Each directory with recognized files is one entry. Write summaries atomically.
Flush one JSON object per line for live timings, for example

```json
{"arm":"decoder","rep":1,"elapsed":2.45,"exact":true}
```

- JSONL files contribute record counts except workload and A100 oracle inputs.
  Timings use seconds in `elapsed`, `seconds`, `elapsed_s` or `elapsed_seconds`.
  The series is `arm`, then `mode`, then the filename stem. Rep zero, warmups,
  smoke.jsonl and profile.jsonl are excluded from means. The plot shows the
  last 48 timed records in file order, with files ordered by modification time.
  Partial final lines wait for a newline. Invalid records mark the directory
  unreadable until repaired. A row with an error or exact=false flags failure.
- The native CLI's `result.json` supplies status and performance samples grouped
  by context and batch. It and `summary.json` also supply top-level numeric
  metrics. A6 `progress.log` events include preflight, smoke, profile, timing,
  all arms done and FAILED. Completion alone does not establish parity.
- For Nsight, export a single local SQLite file beside `trace.json` with
  per-range wall_ns, gpu_active_ns and launch_api_calls. The scrubber expects
  one NVTX blt/ARM/request per arm with blt/ARM/draft and blt/ARM/decoder ranges
  and CUPTI kernel, memcpy and memset tables. It bins the union of activities
  within the request. Uncovered time does not identify a cause. Other trace
  layouts can still show the range table. Raw .nsys-rep files require export.

## Remote runs and evidence

With an authorized, running host and a verified SSH configuration, use
`serve.py --ssh ALIAS`. The server sends the read-only sampler over stdin every
five seconds. It reads /workspace/blt-a100/{result,blt-baseline/runs} and
samples the first GPU with nvidia-smi. Copy the verified results locally to
retain them and enable SQLite replay. This viewer never provisions, stops,
copies or destroys an instance. Follow the separate archive verification
and teardown procedure. Keep secrets out of names, labels and metric fields.
Run directories are ignored by Git. Review evidence before publishing it.

The A100 and paired T4 views use pinned [research evidence](../reports/EXPERIMENTS.md).
Their populations and statistics remain separate from live means.
Run `python3 blt-baseline/observatory/snapshot.py` to build an offline
index.html. To regenerate timeline.json, add `--sqlite /path/to/a6.sqlite`.
The builder checks the original SHA-256 and validates the 16,384 occupancy
bins per arm against reported GPU-active time within 0.2 ms.

Run `python3 -m pytest -c blt-baseline/pyproject.toml blt-baseline/tests/test_observatory.py`
to check discovery, data projection, registration, traces and the archive.
