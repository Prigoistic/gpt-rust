"""Count CPU API time and uncovered GPU time within named Nsight ranges."""

from collections import Counter, defaultdict
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import sys


def summarize(db):
    ranges = db.execute(
        "select start,end,globalTid,text from NVTX_EVENTS "
        "where end is not null and text like 'blt/%'"
    ).fetchall()
    tables = {name for (name,) in db.execute("select name from sqlite_master")}
    activities = []
    for kind in ("KERNEL", "MEMCPY", "MEMSET"):
        table = "CUPTI_ACTIVITY_KIND_" + kind
        if table in tables:
            activities.extend(db.execute(f"select start,end from {table}"))

    totals = defaultdict(Counter)
    for start, end, _, name in ranges:
        clipped = sorted(
            (max(a, start), min(b, end)) for a, b in activities if a < end and b > start
        )
        cursor = start
        busy = 0
        for a, b in clipped:
            busy += max(0, b - max(a, cursor))
            cursor = max(cursor, b)
        totals[name]["wall_ns"] += end - start
        totals[name]["gpu_active_ns"] += busy
        totals[name]["gpu_uncovered_ns"] += end - start - busy

    for start, end, tid, api in db.execute(
        "select r.start,r.end,r.globalTid,s.value "
        "from CUPTI_ACTIVITY_KIND_RUNTIME r join StringIds s on s.id=r.nameId"
    ):
        enclosing = [(b - a, n) for a, b, t, n in ranges if t == tid and a <= start < b]
        if enclosing:
            stage = min(enclosing)[1]
            if "Launch" in api:
                totals[stage]["launch_api_calls"] += 1
                totals[stage]["launch_api_ns"] += end - start
            if "Synchronize" in api:
                totals[stage]["sync_api_ns"] += end - start
    return totals


def check_ranges(totals):
    for arm in ("eager", "encoder", "decoder", "both"):
        for region in ("request", "draft", "decoder"):
            key = f"blt/{arm}/{region}"
            if key not in totals or not totals[key]["gpu_active_ns"]:
                raise ValueError(f"missing or inactive Nsight range {key}")


if __name__ == "__main__":
    path = Path(sys.argv[1]).resolve()
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as conn:
        totals = summarize(conn)
    print(json.dumps(totals, indent=2, sort_keys=True))
    check_ranges(totals)
