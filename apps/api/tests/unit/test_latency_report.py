"""Gate, report and seeding logic of the latency benchmark (no server needed)."""

import json
import math
from datetime import UTC, datetime

import pytest

from latency_bench.run import (
    evaluate_gate,
    max_bucket_bound,
    render_markdown,
    runtime_view,
    server_view,
    sustained_rate,
)
from latency_bench.seed import (
    COLUMNS,
    INDEX,
    TABLE,
    asyncpg_dsn,
    check_plan,
    endpoint_sql,
    symbols,
    synthetic_rows,
)
from latency_bench.stats import Histogram


def step(rate, p99, *, errors=0, achieved=None, reconciled=True, lag_limited=False):
    return {
        "mode": "open" if rate is not None else "closed",
        "target_rps": rate,
        "concurrency": 64,
        "achieved_rps": rate if achieved is None else achieved,
        "errors": errors,
        "error_rate": errors / 100,
        "error_kinds": {"status_500": errors} if errors else {},
        "responses": 100,
        "latency_ms": {"p50": p99 / 4, "p95": p99 / 2, "p99": p99, "max": p99 * 2},
        "dispatch_lag_ms": {"p99": 50.0 if lag_limited else 0.5},
        "generator_limited": lag_limited,
        "server": {"count": 100 if reconciled else 97, "p99_ms_estimate": p99 / 2},
        "reconciled": reconciled,
    }


SLO = {
    "objectives": [
        {"scenario": "health_live", "rate": 200, "p99_ms": 25},
        {"scenario": "market_events", "rate": 200, "p99_ms": 60},
    ]
}


def results(health_steps, market_steps):
    return [
        {"scenario": "health_live", "steps": health_steps},
        {"scenario": "market_events", "steps": market_steps},
    ]


def test_gate_passes_when_every_objective_is_met():
    passed, findings = evaluate_gate(
        results([step(100, 4), step(200, 5)], [step(200, 30), step(None, 80)]), SLO
    )
    assert passed
    assert findings == [
        "PASS health_live@200 rps: p99 5 ms <= 25 ms",
        "PASS market_events@200 rps: p99 30 ms <= 60 ms",
    ]


@pytest.mark.parametrize(
    ("market_step", "reason"),
    [
        (step(200, 61), "p99 61 ms > 60 ms"),
        (step(200, 10, errors=1), "error rate 0.01"),
        (step(200, 10, achieved=150.0), "achieved 150.0 rps < 95% of target"),
        (step(200, 10, lag_limited=True), "load generator fell behind"),
        (step(200, 10, reconciled=False), "server counted 97 requests"),
    ],
)
def test_gate_fails_on_each_kind_of_violation(market_step, reason):
    passed, findings = evaluate_gate(results([step(200, 5)], [market_step]), SLO)
    assert not passed
    assert any(f.startswith("FAIL") and reason in f for f in findings), findings


def test_gate_fails_when_an_objective_step_was_not_run():
    passed, findings = evaluate_gate(results([step(100, 5)], [step(200, 5)]), SLO)
    assert not passed
    assert "FAIL health_live@200 rps: step was not run" in findings


def test_sustained_rate_is_the_highest_clean_open_loop_step():
    steps = [
        step(50, 5),
        step(100, 8),
        step(200, 90),
        step(400, 5000, achieved=230.0),
        step(None, 120),
    ]
    assert sustained_rate(steps, 100.0) == 200
    assert sustained_rate(steps, 10.0) == 100
    assert sustained_rate([step(50, 500)], 100.0) is None


def test_server_view_takes_the_delta_between_scrapes():
    inf = math.inf
    before = Histogram(((0.001, 5.0), (0.01, 10.0), (inf, 10.0)), 10.0, 0.02)
    after = Histogram(((0.001, 5.0), (0.01, 110.0), (inf, 110.0)), 110.0, 0.52)
    view = server_view(before, after)
    assert view["count"] == 100
    assert view["mean_ms"] == 5.0
    assert view["p50_ms_estimate"] == pytest.approx(5.5)
    # First scrape of a route that had no traffic yet.
    empty = Histogram((), 0.0, 0.0)
    assert server_view(empty, after)["count"] == 110


def test_markdown_report_carries_the_conditions_and_the_gate():
    report = {
        "environment": {
            "cpu_count": 4,
            "python": "3.11.9",
            "server": "uvicorn, 1 worker",
        },
        "results": results([step(200, 5)], [step(200, 30), step(None, 80)]),
        "sustained_p99_limit_ms": 100.0,
        "sustained_rps": {"health_live": 200.0, "market_events": None},
        "gate": {"passed": True, "findings": ["PASS x"]},
    }
    text = render_markdown(report)
    assert text.startswith("Synthetic data on one machine")
    assert "| `market_events` | closed ×64 | – |" in text
    assert "`market_events` – rps" in text
    assert "**Gate: passed**" in text and "- PASS x" in text


def test_synthetic_rows_are_labelled_unique_and_ordered():
    now = datetime(2026, 12, 22, 12, 0, tzinfo=UTC)
    names = symbols(3)
    rows = list(synthetic_rows(10, names, now, seed=1))
    assert len(rows) == 10
    assert all(len(row) == len(COLUMNS) for row in rows)
    record = dict(zip(COLUMNS, rows[0], strict=True))
    assert record["source"] == "synthetic"
    assert json.loads(record["raw_event"])["provenance"]["dataset"] == (
        "synthetic-latency-benchmark"
    )
    keys = {(r[0], r[1], r[2]) for r in rows}  # (topic, partition, offset)
    assert len(keys) == 10
    btc = [r for r in rows if r[6] == "BTCUSDT"]
    assert [r[7] for r in btc] == sorted(r[7] for r in btc)
    assert max(r[7] for r in rows) < now
    assert rows == list(synthetic_rows(10, names, now, seed=1))  # reproducible


def test_symbols_and_dsn_helpers():
    assert symbols(2) == ["BTCUSDT", "ETHUSDT"]
    assert len(set(symbols(12))) == 12
    assert (
        asyncpg_dsn("postgresql+asyncpg://u:p@h:5432/db")
        == "postgresql://u:p@h:5432/db"
    )
    with pytest.raises(ValueError):
        asyncpg_dsn("sqlite:///x.db")


def test_endpoint_sql_is_the_routers_query():
    sql = endpoint_sql("BTCUSDT", 20)
    assert f"FROM {TABLE}" in sql
    assert "WHERE raw_kafka_price_events.symbol = 'BTCUSDT'" in sql
    assert "ORDER BY raw_kafka_price_events.observed_at DESC" in sql
    assert sql.rstrip().endswith("LIMIT 20")


def explain(plan):
    return [{"Plan": plan, "Execution Time": 0.08, "Planning Time": 0.2}]


def test_plan_check_accepts_an_index_scan():
    plan = {
        "Node Type": "Limit",
        "Plans": [
            {
                "Node Type": "Incremental Sort",
                "Plans": [
                    {
                        "Node Type": "Index Scan",
                        "Relation Name": TABLE,
                        "Index Name": INDEX,
                        "Actual Rows": 21,
                    }
                ],
            }
        ],
    }
    result = check_plan(explain(plan), TABLE, INDEX)
    assert result["ok"] and result["uses_index"] and not result["seq_scan"]
    assert [n["node"] for n in result["nodes"]] == [
        "Limit",
        "Incremental Sort",
        "Index Scan",
    ]
    assert result["execution_ms"] == 0.08


def test_plan_check_rejects_a_full_table_scan():
    plan = {
        "Node Type": "Limit",
        "Plans": [
            {
                "Node Type": "Sort",
                "Plans": [{"Node Type": "Seq Scan", "Relation Name": TABLE}],
            }
        ],
    }
    result = check_plan(explain(plan), TABLE, INDEX)
    assert not result["ok"] and result["seq_scan"] and not result["uses_index"]
    other_index = {
        "Node Type": "Index Scan",
        "Relation Name": TABLE,
        "Index Name": "some_other_index",
    }
    assert not check_plan(explain(other_index), TABLE, INDEX)["ok"]


def runtime_text(gc_counts, gc_sum, lag_counts, opened):
    bounds = ["0.001", "0.01", "0.1", "+Inf"]
    lines = []
    for bound, count in zip(bounds, gc_counts, strict=True):
        lines.append(
            f'sentinance_gc_pause_seconds_bucket{{generation="2",le="{bound}"}} {count}'
        )
    lines.append(f'sentinance_gc_pause_seconds_count{{generation="2"}} {gc_counts[-1]}')
    lines.append(f'sentinance_gc_pause_seconds_sum{{generation="2"}} {gc_sum}')
    for bound, count in zip(bounds, lag_counts, strict=True):
        lines.append(
            f'sentinance_event_loop_lag_seconds_bucket{{le="{bound}"}} {count}'
        )
    lines.append(f"sentinance_event_loop_lag_seconds_count {lag_counts[-1]}")
    lines.append("sentinance_event_loop_lag_seconds_sum 0.5")
    lines.append(f"sentinance_db_connections_opened_total {opened}")
    return "\n".join(lines) + "\n"


def test_runtime_view_reports_gc_lag_and_new_connections_between_scrapes():
    before = runtime_text([1, 2, 2, 2], 0.004, [50, 60, 60, 60], 10)
    after = runtime_text([1, 2, 4, 5], 0.304, [150, 170, 171, 171], 16)
    view = runtime_view(before, after)
    assert view == {
        "gc_gen2_pauses": 3,
        "gc_gen2_ms": 300.0,
        "gc_gen2_max_le_ms": None,  # one pause beyond the last finite bucket
        "loop_lag_max_le_ms": 100.0,
        "db_connections_opened": 6,
    }
    assert runtime_view("", "") == {}


def test_max_bucket_bound_is_an_upper_bound_on_the_largest_observation():
    inf = math.inf
    assert (
        max_bucket_bound(Histogram(((0.01, 3.0), (0.1, 4.0), (inf, 4.0)), 4.0, 0.1))
        == 0.1
    )
    assert max_bucket_bound(Histogram(((0.01, 0.0), (inf, 0.0)), 0.0, 0.0)) is None
