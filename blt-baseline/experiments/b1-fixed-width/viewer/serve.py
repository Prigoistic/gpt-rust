"""Loopback-only trace viewer. Set BLT_SSH_HOST and BLT_SSH_KEY to enable the T4 capture."""
import json
import os
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parent
FILES = {"": ("index.html", "text/html"), "viewer.css": ("viewer.css", "text/css"),
         "viewer.js": ("viewer.js", "text/javascript"), "traces.json": ("traces.json", "application/json")}
LOCK = threading.Lock()
HOST = os.environ.get("BLT_SSH_HOST")
KEY = os.environ.get("BLT_SSH_KEY")

class Handler(BaseHTTPRequestHandler):
    def allowed(self):
        return self.headers.get("Host") in {f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}"}

    def do_GET(self):
        if not self.allowed():
            return self.send_error(403)
        name = urlsplit(self.path).path.lstrip("/")
        if name == "capabilities":
            data, mime = json.dumps({"live":bool(HOST and KEY)}).encode(), "application/json"
        elif name in FILES:
            file, mime = FILES[name]
            data = (ROOT / file).read_bytes()
        else:
            return self.send_error(404)
        self.send_response(200)
        self.send_header("Content-Type", mime+"; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        if not self.allowed() or self.headers.get("Origin") != "http://"+self.headers["Host"]:
            return self.send_error(403)
        prompt = self.path.removeprefix("/capture/")
        if self.path != "/capture/"+prompt or prompt not in ("prose","code","hindi"):
            return self.send_error(404)
        if not HOST or not KEY:
            return self.send_error(503)
        if not LOCK.acquire(blocking=False):
            return self.send_error(409)
        try:
            self.send_response(200)
            self.send_header("Content-Type","application/x-ndjson")
            self.send_header("Cache-Control","no-store")
            self.end_headers()
            cmd = ("cd ~/blt-m1-20261117 && PYTHONPATH=src HF_HUB_OFFLINE=1 "
                   "~/blt-baseline-20261107/.venv/bin/python -u - --config configs/azure-t4-length-aware.json "
                   "--probes ~/blt-b1-20261122 --prompt "+prompt)
            with (ROOT/"capture.py").open("rb") as script, subprocess.Popen(
                ["ssh","-i",KEY,"-o","BatchMode=yes","-o","StrictHostKeyChecking=yes","-o","ConnectTimeout=10",HOST,cmd],
                stdin=script,stdout=subprocess.PIPE) as proc:
                try:
                    for line in proc.stdout:
                        if line.startswith(b"BLT_EVENT "):
                            self.wfile.write(line[10:])
                            self.wfile.flush()
                    if proc.wait():
                        self.wfile.write(b'{"kind":"error","message":"GPU capture failed. Check the server log."}\n')
                finally:
                    if proc.poll() is None:
                        proc.terminate()
        finally:
            LOCK.release()

if __name__ == "__main__":
    ThreadingHTTPServer(("127.0.0.1",8764),Handler).serve_forever()
