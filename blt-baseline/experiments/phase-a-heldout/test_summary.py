"""Check that an early EOS is counted and a single changed ID blocks promotion."""

import json
from pathlib import Path
import unittest

from summarize import analyze


class HeldoutDecision(unittest.TestCase):
    def test_distinct_output_and_milestone_gates(self):
        manifest = (
            Path(__file__).resolve().parent.parent / "phase-a-hardware/manifest.json"
        )
        docs = [
            r["id"]
            for r in json.loads(manifest.read_text())
            if r["split"] == "evaluation"
        ]
        blt, qwen = [], []
        for n in docs:
            ids = [70, 2] if n == docs[0] else [70] * 128
            blt.append(dict(phase="oracle", prompt=n, ids=ids))
            for c in (32, 128):
                for w in (1, 8):
                    for i in range(4):
                        generated = ids[:c]
                        mismatch = n == docs[1] and (c, w, i) == (128, 8, 2)
                        if mismatch:
                            generated = [72] + generated[1:]
                        count = sum(s >= 4 for s in generated)
                        blt.append(
                            dict(
                                phase="request",
                                prompt=n,
                                cap=c,
                                width=w,
                                rep=i,
                                ids=generated,
                                exact=not mismatch,
                                raw_bytes=count,
                                elapsed=1 if w == 1 else 0.75,
                                first_visible_s=0.1,
                                setup_s=0,
                                checked=0,
                                changed=0,
                                peak_bytes=6,
                                milestones={
                                    str(k): 0.5 for k in (32, 128) if count >= k
                                },
                            )
                        )
            for i in (0, 1):
                qwen.append(
                    dict(
                        event="calibration",
                        prompt=n,
                        rep=i,
                        output="q" * 128,
                        output_bytes=128,
                        milestones={"32": 0.05, "128": 0.2},
                        first_visible_s=0.01,
                        stop="length",
                    )
                )
        result = analyze(manifest, blt, qwen)
        self.assertFalse(result["confirmed"])
        self.assertEqual(result["mismatch_documents"], [docs[1]])
        self.assertEqual(result["milestones"]["128"]["excluded"], [docs[0]])
        self.assertAlmostEqual(result["completion_saving"], 0.25)
