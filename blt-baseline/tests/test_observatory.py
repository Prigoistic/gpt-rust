"""Public evidence, monitoring and experiment registration without a GPU."""

import json
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

OBS = Path(__file__).resolve().parents[1] / "observatory"


@pytest.fixture(autouse=True)
def modules(monkeypatch):
    monkeypatch.syspath_prepend(str(OBS))


def test_discover_append_repair_and_remove(tmp_path):
    from observe import scan

    cache = {}

    def refresh():
        return scan([("runs", tmp_path)], cache)

    assert refresh() == []
    folder = tmp_path / "nested" / "trial"
    folder.mkdir(parents=True)
    path = folder / "timing.jsonl"
    path.write_text('{"elapsed":9,"rep":0,"prompt":"private"}\n{"elapsed":1')
    assert refresh()[0]["counts"] == {"timing": 1}
    assert refresh()[0]["totals"] == {}
    with path.open("a") as f:
        f.write(',"arm":"encoder","rep":1}\n')
    assert refresh()[0]["totals"] == {"encoder": [1, 1]}
    assert "private" not in json.dumps(refresh())
    bad = tmp_path / "bad.jsonl"
    bad.write_text("invalid\n")
    assert {r["phase"] for r in refresh()} == {"Unreadable", "Recorded"}
    bad.write_text('{"exact":false}\n')
    assert {r["phase"] for r in refresh()} == {"FAILED", "Recorded"}
    path.unlink()
    bad.unlink()
    assert not refresh() and not cache


def test_progress_and_failure_precedence(tmp_path):
    from observe import scan

    def latest():
        return scan([("runs", tmp_path)], {})[0]

    log = tmp_path / "progress.log"
    log.write_text(
        "timestamp timing\ntimestamp secret content\ntimestamp all arms done"
    )
    assert latest()["phase"] == "timing"
    with log.open("a") as f:
        f.write("\n")
    assert latest()["phase"] == "COMPLETED"
    (tmp_path / "result.json").write_text(
        '{"status":"BLOCKED","n":7,"loss":NaN,"text":"private"}'
    )
    assert latest()["phase"] == "BLOCKED"
    assert latest()["metrics"] == {"n": 7}
    (tmp_path / "run.json").write_text('{"status":"FAILED"}')
    assert latest()["phase"] == "FAILED"


@pytest.mark.parametrize(("code", "state"), [(0, "COMPLETED"), (7, "FAILED")])
def test_registered_command(tmp_path, monkeypatch, code, state):
    import run
    from observe import scan

    monkeypatch.setattr(run, "ROOT", tmp_path)
    program = """import os,sys,json,pathlib
p=pathlib.Path(sys.argv[1])
assert str(p)==os.environ["BLT_RUN_DIR"]
assert json.loads((p/"run.json").read_text())["status"]=="RUNNING"
sys.exit(int(sys.argv[2]))"""
    monkeypatch.setattr(
        sys,
        "argv",
        ["run.py", "test", sys.executable, "-c", program, "{run}", str(code)],
    )
    assert run.main() == code
    (row,) = scan([("runs", tmp_path)], {})
    assert row["phase"] == state and row["metrics"]["runtime_s"] >= 0
    assert program not in next(tmp_path.glob("*/run.json")).read_text()


def test_binned_trace_clips_and_unions(tmp_path):
    from serve import load_trace

    path = tmp_path / "example.sqlite"
    db = sqlite3.connect(path)
    db.executescript("""
    CREATE TABLE NVTX_EVENTS(start,end,text);
    INSERT INTO NVTX_EVENTS VALUES (1000000,5000000,'blt/test/request'),(2000000,3000000,'blt/test/decoder');
    CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(start,end);
    CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY(start,end);
    CREATE TABLE CUPTI_ACTIVITY_KIND_MEMSET(start,end);
    INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (0,2500000);
    INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (2000000,3000000);
    INSERT INTO CUPTI_ACTIVITY_KIND_MEMSET VALUES (4000000,6000000);
    """)
    db.close()
    trace = load_trace(path)["test"]
    assert trace["decoder"] == [[1, 2]]
    assert trace["ms"] == 4
    assert sum(trace["busy"]) / len(trace["busy"]) == 75


def test_dashboard_archive():
    from snapshot import build

    html = build().decode()
    data = json.loads(html.split('id="archive">')[1].split("</script>")[0])
    assert len(data["samples"]) == 128 and len(data["pairs"]) == 47
    assert set(data["lines"]) == {"eager", "encoder", "decoder", "both"}


def test_ssh_transport(monkeypatch):
    import serve

    def fake(command, **options):
        assert "-oStrictHostKeyChecking=yes" in command
        assert command[-2:] == ["lab", "python3 -"]
        assert options["input"] == (OBS / "observe.py").read_text()
        return subprocess.CompletedProcess(
            command, 0, stdout='{"runs":[],"gpu":null}\n'
        )

    monkeypatch.setattr(subprocess, "run", fake)
    assert serve.remote("lab") == {"runs": [], "gpu": None}


def test_native_cli_samples(tmp_path):
    from observe import scan

    case = {
        "actual_context_bytes": 128,
        "batch_size": 2,
        "samples": [{"elapsed_seconds": 1.4, "generated_ids": [222]}],
    }
    (tmp_path / "result.json").write_text(
        json.dumps({"status": "COMPLETED", "performance": [case]})
    )
    (row,) = scan([("runs", tmp_path)], {})
    assert row["totals"] == {"128 B / batch 2": [1, 1.4]}
    assert "generated_ids" not in json.dumps(row)
