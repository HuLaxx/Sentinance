"""The PR comment shows results, and log tails only when something failed."""

import json

from latency_bench.ci_comment import compose

JUNIT = """<?xml version="1.0"?>
<testsuites><testsuite name="pytest" tests="10" failures="1" errors="0" skipped="2">
</testsuite></testsuites>"""


def write_artifacts(tmp_path):
    (tmp_path / "junit.xml").write_text(JUNIT)
    (tmp_path / "coverage.xml").write_text('<coverage line-rate="0.934"></coverage>')
    (tmp_path / "seed.json").write_text(
        json.dumps(
            {
                "ledger": {
                    "rows_seeded": 500000,
                    "symbols": ["BTCUSDT", "ETHUSDT"],
                    "copy_rows_per_s": 71463.9,
                    "plan": {
                        "ok": True,
                        "execution_ms": 0.076,
                        "nodes": [
                            {"node": "Limit", "index": None},
                            {"node": "Index Scan", "index": "ix_symbol_time"},
                        ],
                    },
                }
            }
        )
    )
    (tmp_path / "bench.md").write_text("| table |\n")
    (tmp_path / "control_gc_freeze_off.md").write_text("| control table |\n")
    (tmp_path / "control_lazy_pool.md").write_text("| pool table |\n")
    (tmp_path / "bench.json").write_text(
        json.dumps(
            {
                "results": [
                    {
                        "scenario": "market_events",
                        "steps": [
                            {
                                "mode": "open",
                                "target_rps": 200.0,
                                "window_utc": [
                                    "2026-12-22T21:08:01.123+00:00",
                                    "2026-12-22T21:08:16.456+00:00",
                                ],
                                "worst_due_at_s": 7.25,
                            }
                        ],
                    }
                ]
            }
        )
    )
    (tmp_path / "pg_stats.txt").write_text("== before\nlast_autovacuum | 21:07:59\n")
    (tmp_path / "bench.log").write_text("\n".join(f"line {i}" for i in range(100)))


def test_success_comment_has_results_and_no_log_tails(tmp_path):
    write_artifacts(tmp_path)
    text = compose(
        tmp_path,
        {
            "OUTCOME_TESTS": "success",
            "OUTCOME_BENCHMARK": "success",
            "HEAD_SHA": "abcdef123",
        },
    )
    assert text.startswith("### API latency benchmark: ✅ passed")
    assert "`abcdef1`" in text
    assert "7 passed, 1 failed, 2 skipped" in text
    assert "93.4%" in text
    assert "500,000 events across 2 symbols" in text
    assert "Limit → Index Scan (ix_symbol_time)" in text
    assert "| table |" in text
    assert "Control: GC heap freeze off" in text and "| control table |" in text
    assert "Control: previous lazy pool" in text and "| pool table |" in text
    assert "market_events      open     200  21:08:01.123–21:08:16.456  +7.25 s" in text
    assert "last_autovacuum | 21:07:59" in text
    assert "Log tails" not in text


def test_failure_comment_carries_the_tail_of_each_log(tmp_path):
    write_artifacts(tmp_path)
    text = compose(
        tmp_path, {"OUTCOME_TESTS": "success", "OUTCOME_BENCHMARK": "failure"}
    )
    assert text.startswith("### API latency benchmark: ❌ failed")
    assert "<summary>bench.log</summary>" in text
    assert "line 99" in text and "line 39" not in text  # last 60 lines only
    assert "uvicorn.log" not in text  # only logs that exist


def test_missing_artifacts_still_produce_a_comment(tmp_path):
    text = compose(tmp_path, {"OUTCOME_SEED": "failure"})
    assert "| seed | failure |" in text


def test_numbered_outcomes_keep_their_order_and_drop_the_number(tmp_path):
    text = compose(
        tmp_path,
        {
            "OUTCOME_2_SEED_AND_PLAN": "success",
            "OUTCOME_1_TESTS": "success",
            "OUTCOME_3_AGENT_AB": "",
        },
    )
    rows = [line for line in text.splitlines() if line.startswith("| ") and "|" in line]
    assert rows[2:] == [
        "| tests | success |",
        "| seed and plan | success |",
        "| agent ab | skipped |",
    ]
