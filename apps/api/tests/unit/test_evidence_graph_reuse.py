"""The evidence graph is compiled once and is safe to share across threads."""

from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta

from langgraph.graph.state import StateGraph

import evidence_agent
from evidence_agent import evidence_graph, run_evidence_agent
from experiment_registry import register_report
from forecast_model import evaluate_model


def report(slope: float) -> dict:
    start = datetime(2026, 1, 1, tzinfo=UTC)
    points = [
        (start + timedelta(minutes=i), 100.0 + slope * i + (i % 3)) for i in range(40)
    ]
    result = evaluate_model(points, train_end=20, validation_end=30)
    result.update({"symbol": "BTCUSDT", "manifest_sha256": "b" * 64})
    return result


def test_graph_is_compiled_once_per_process(monkeypatch, tmp_path):
    digest = register_report(tmp_path, report(1.0))
    path = tmp_path / f"{digest}.json"
    compiles = {"n": 0}
    original = StateGraph.compile

    def counting_compile(self, *args, **kwargs):
        compiles["n"] += 1
        return original(self, *args, **kwargs)

    monkeypatch.setattr(StateGraph, "compile", counting_compile)
    evidence_graph.cache_clear()
    try:
        for _ in range(5):
            result = run_evidence_agent("compare forecasts", path, digest)
            assert result["status"] == "historical_evaluation"
        assert compiles["n"] == 1
        assert evidence_graph() is evidence_graph()
    finally:
        evidence_graph.cache_clear()


def test_concurrent_requests_keep_their_own_report_and_timing(tmp_path):
    pinned = []
    for slope in (0.5, 2.0, 5.0):
        digest = register_report(tmp_path, report(slope))
        pinned.append((tmp_path / f"{digest}.json", digest))
    expected = {
        digest: run_evidence_agent("compare forecasts", path, digest)[
            "statistical_results"
        ]
        for path, digest in pinned
    }

    def call(i: int) -> tuple[str, dict]:
        path, digest = pinned[i % len(pinned)]
        return digest, run_evidence_agent("compare forecasts", path, digest)

    with ThreadPoolExecutor(max_workers=8) as pool:
        outcomes = list(pool.map(call, range(48)))
    for digest, result in outcomes:
        assert result["citation"] == "sha256:" + digest
        assert result["statistical_results"] == expected[digest]
        assert [step["step"] for step in result["trace"]] == [
            "retrieve",
            "analyze",
            "finalize",
        ]
        assert result["latency_ms"] >= 0


def test_unsupported_query_and_no_closures_over_request_data(tmp_path):
    result = run_evidence_agent("buy bitcoin now", tmp_path / "missing", "0" * 64)
    assert result["status"] == "unsupported_query"
    assert result["trace"][0] == {"step": "retrieve", "status": "not_requested"}
    # Node functions are module level: nothing request-specific is captured.
    for node in (
        evidence_agent._retrieve,
        evidence_agent._analyze,
        evidence_agent._finalize,
    ):
        assert node.__closure__ is None
