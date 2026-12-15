import sqlite3

from summarize_attribution import summarize


def test_attribution_follows_launch_thread_and_innermost_range():
    with sqlite3.connect(":memory:") as db:
        db.executescript("""
            CREATE TABLE NVTX_EVENTS(start, end, globalTid, text, textId);
            CREATE TABLE StringIds(id, value);
            CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME(start, correlationId, globalTid);
            CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(start, end, correlationId, globalPid, shortName);
            INSERT INTO StringIds VALUES
                (1, 'ampere_sgemm_test'), (2, 'fmha_cutlassF_f32_test'),
                (3, 'blt/entropy_forward');
            INSERT INTO NVTX_EVENTS VALUES
                (0, 30, 16777217, 'blt/request', NULL),
                (1, 20, 16777217, 'blt/patcher', NULL),
                (4, 8, 16777217, NULL, 3),
                (3, 9, 16777218, 'blt/draft', NULL);
            INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES
                (5, 10, 16777217), (10, 11, 16777217), (6, 10, 33554433),
                (8, 12, 16777217);
            INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES
                (35, 42, 10, 16777216, 1),
                (42, 45, 11, 16777216, 2),
                (45, 46, 12, 16777216, 1),
                (50, 52, 10, 33554432, 1),
                (52, 55, 99, 16777216, 1);
        """)
        assert summarize(db) == {
            "blt/entropy_forward": {"kernels": 1, "kernel_ns": 7, "sgemm_ns": 7},
            "blt/patcher": {
                "kernels": 2,
                "kernel_ns": 4,
                "fp32_attention_ns": 3,
                "sgemm_ns": 1,
            },
            "unattributed": {"kernels": 2, "kernel_ns": 5, "sgemm_ns": 5},
        }
