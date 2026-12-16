"""Loopback BLT run registry, GPU monitor and offline research viewer."""

import argparse
import hashlib
import json
import re
import sqlite3
import subprocess
import threading
import time
from collections import deque
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from observe import scan
from snapshot import build, timeline

HERE = Path(__file__).resolve().parent


def remote(alias):
    script = (HERE / "observe.py").read_text()
    result = subprocess.run(
        [
            "ssh",
            "-oBatchMode=yes",
            "-oStrictHostKeyChecking=yes",
            "-oConnectTimeout=6",
            alias,
            "python3 -",
        ],
        input=script,
        text=True,
        capture_output=True,
        check=True,
        timeout=12,
    )
    return json.loads(result.stdout.splitlines()[-1])


def load_trace(path):
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.execute("PRAGMA trusted_schema=OFF")
        names = [
            name.split("/")[1]
            for (name,) in db.execute(
                "SELECT DISTINCT text FROM NVTX_EVENTS WHERE text LIKE 'blt/%/request'"
            )
            if re.fullmatch(r"blt/[a-zA-Z0-9_-]+/request", name)
        ]
        return {name: timeline(db, name) for name in names}


def monitor(server, args):
    history = deque(maxlen=60)
    cache = {}
    traces = {}
    base = HERE.parent
    roots = [
        ("runs", base / "runs"),
        ("project", base.parent / "runs"),
        ("result", base.parent / "result"),
    ]
    roots.extend((f"watch-{i + 1}", p.resolve()) for i, p in enumerate(args.root))
    roots = list({p: (name, p) for name, p in roots}.values())
    while True:
        runs = scan(roots, cache)
        available = {}
        by_name = {r["name"]: r for r in runs}
        for folder, (_, row) in cache.items():
            if not (folder / "trace.json").is_file():
                continue
            paths = [
                p for p in folder.glob("*.sqlite") if p.is_file() and not p.is_symlink()
            ]
            if len(paths) != 1:
                continue
            path = paths[0]
            try:
                stamp = path.stat().st_mtime_ns
                if path not in traces or traces[path][0] != stamp:
                    traces[path] = (stamp, json.dumps(load_trace(path)).encode())
                item = by_name[row["name"]]
                item["traceId"] = hashlib.sha256(f"{path}:{stamp}".encode()).hexdigest()
                available[item["traceId"]] = traces[path][1]
            except (OSError, sqlite3.Error, TypeError, ValueError, ArithmeticError):
                continue
        traces = {path: v for path, v in traces.items() if path.parent in cache}
        offline = False
        if args.ssh:
            try:
                sample = remote(args.ssh)
                runs.extend(sample["runs"])
                if sample["gpu"]:
                    history.append(sample["gpu"])
            except (OSError, ValueError, KeyError, subprocess.SubprocessError):
                offline = True
        runs.sort(key=lambda r: r["updated"], reverse=True)
        server.traces = available
        server.state = dict(
            runs=runs, history=list(history), updated=time.time(), offline=offline
        )
        time.sleep(5 if args.ssh else 2)


class View(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.headers.get("Host") not in (
            f"localhost:{self.server.server_port}",
            f"127.0.0.1:{self.server.server_port}",
        ):
            return self.send_error(403)
        if self.path in ("/", "/index.html"):
            data, mime = self.server.page, "text/html"
        elif self.path == "/status":
            data, mime = (
                json.dumps(self.server.state, allow_nan=False).encode(),
                "application/json",
            )
        elif (
            self.path.startswith("/trace/")
            and (raw := self.server.traces.get(self.path[7:])) is not None
        ):
            data, mime = raw, "application/json"
        else:
            return self.send_error(404)
        self.send_response(200)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--root",
        type=Path,
        action="append",
        default=[],
        help="Additional run tree, repeatable",
    )
    p.add_argument("--ssh", help="Existing SSH config alias for the A6 runtime")
    p.add_argument("--port", type=int, default=8777)
    args = p.parse_args()
    if args.ssh and not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]*", args.ssh):
        p.error("Use a configured SSH alias")

    server = ThreadingHTTPServer(("127.0.0.1", args.port), View)
    server.state = dict(runs=[])
    server.traces = {}
    server.page = build()
    threading.Thread(target=monitor, args=(server, args), daemon=True).start()
    print(f"http://127.0.0.1:{args.port}", flush=True)
    server.serve_forever()
