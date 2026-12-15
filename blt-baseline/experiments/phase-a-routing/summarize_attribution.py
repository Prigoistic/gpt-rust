"""Attribute Nsight Systems kernel duration to the innermost BLT CPU launch range."""

import argparse
from collections import Counter
from contextlib import closing
import json
from pathlib import Path
import sqlite3


def summarize(db):
    rows = db.execute("""
        WITH ranges AS (
            SELECT n.start, n.end, n.globalTid, COALESCE(n.text, s.value) AS label
            FROM NVTX_EVENTS n LEFT JOIN StringIds s ON n.textId = s.id
            WHERE n.end IS NOT NULL AND COALESCE(n.text, s.value) LIKE 'blt/%'
        )
        SELECT COALESCE((
            SELECT label FROM ranges n
            WHERE n.globalTid = r.globalTid AND n.start <= r.start AND r.start < n.end
            ORDER BY n.end - n.start, n.start DESC
            LIMIT 1
        ), 'unattributed'), s.value, k.end - k.start
        FROM CUPTI_ACTIVITY_KIND_KERNEL k
        JOIN StringIds s ON s.id = k.shortName
        LEFT JOIN CUPTI_ACTIVITY_KIND_RUNTIME r
            ON r.correlationId = k.correlationId AND r.globalTid >> 24 = k.globalPid >> 24
    """)
    totals = {}
    for stage, kernel, duration in rows:
        counts = totals.setdefault(stage, Counter())
        counts["kernels"] += 1
        counts["kernel_ns"] += duration
        if kernel.startswith("ampere_sgemm"):
            counts["sgemm_ns"] += duration
        if kernel.startswith("fmha_cutlassF_f32"):
            counts["fp32_attention_ns"] += duration
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sqlite", type=Path)
    args = parser.parse_args()
    with closing(
        sqlite3.connect(args.sqlite.resolve().as_uri() + "?mode=ro", uri=True)
    ) as db:
        totals = summarize(db)
    print(json.dumps(totals, indent=2, sort_keys=True))
    if not any(stage.startswith("blt/") for stage in totals):
        parser.exit(1, "no GPU kernels linked to BLT launch ranges\n")


if __name__ == "__main__":
    main()
