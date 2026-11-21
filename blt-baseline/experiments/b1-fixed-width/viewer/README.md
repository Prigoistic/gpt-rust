# BLT byte stream viewer

Run `python3 serve.py` in this directory and open http://127.0.0.1:8764. Recorded replay works offline. The bundled traces are fresh instrumented executions of the B1 probes on the T4, one warmed 40-symbol generation per policy and prompt. Each captured ID stream matched a separate greedy M1 run. The viewer aligns runs at request start and decodes only complete UTF-8 prefixes. Each square marks a real byte at host commit. The dot marks the first complete non-whitespace character. Decimal values in the table come from individual traces and can differ from the three-run medians in the B1 report.

Choose a prompt, scrub or play at wall-clock speed, or slow the replay to inspect a block. In live mode the local server runs the three policies in series. Model load and warmup occur before each request clock starts. Transport and browser painting can batch events. The time labels use the remote host clock.

For fresh runs, set BLT_SSH_HOST and BLT_SSH_KEY in the server environment. The target must have the original T4 deployment and measured stream probes at the paths in serve.py. The private key stays on the local machine. Starting a capture runs the existing offline weights and streams observations over SSH. This server binds to loopback.
