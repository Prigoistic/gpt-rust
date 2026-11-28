"""Recompute the versioned Phase A evidence through each experiment's CLI."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

EXPERIMENTS = Path(__file__).resolve().parents[1] / "experiments"


def check_json(actual, expected, path="$"):
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys(), path
        for key in expected:
            check_json(actual[key], expected[key], f"{path}.{key}")
    elif isinstance(expected, list):
        assert len(actual) == len(expected), path
        for i, (a, e) in enumerate(zip(actual, expected)):
            check_json(a, e, f"{path}[{i}]")
    elif isinstance(expected, float):
        assert actual == pytest.approx(expected, rel=1e-10, abs=1e-12), path
    else:
        assert type(actual) is type(expected) and actual == expected, path


@pytest.mark.parametrize(
    ("directory", "command", "archive"),
    [
        ("phase-a-hardware", ["summarize.py"], "summary.json"),
        ("phase-a-development", ["summarize.py", "timing.jsonl.gz"], "summary.json"),
        (
            "phase-a-development",
            [
                "verify_parity.py",
                "requests.jsonl",
                "repair.jsonl",
                "../phase-a-hardware/manifest.json",
                "parity-fixture.json",
            ],
            "parity-summary.json",
        ),
        (
            "phase-a-heldout",
            [
                "summarize.py",
                "../phase-a-hardware/manifest.json",
                "blt.jsonl.gz",
                "qwen.jsonl.gz",
            ],
            "summary.json",
        ),
        (
            "phase-a-bottleneck",
            [
                "summarize.py",
                "requests.jsonl.gz",
                "../phase-a-development/repair.jsonl",
                "--window",
                "window.jsonl.gz",
            ],
            "summary.json",
        ),
        ("phase-a-routing", ["trace_audit.py"], "trace_summary.json"),
    ],
)
def test_archive(directory, command, archive):
    folder = EXPERIMENTS / directory
    result = subprocess.run(
        [sys.executable, *command],
        cwd=folder,
        check=True,
        capture_output=True,
        text=True,
    )
    check_json(json.loads(result.stdout), json.loads((folder / archive).read_text()))
