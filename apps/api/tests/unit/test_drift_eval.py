"""Drift / registry evaluation: data pinning, injections, gate, report and PR comment."""

import copy
import json
import math
import random

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from evals import drift_eval
from evals.drift_eval_comment import MARKER, build_comment
from model_registry import ModelRegistry, PromotionPolicy
from routers.model_ops_router import router


@pytest.fixture(scope="module")
def report():
    return drift_eval.run(benchmark_enabled=False)


@pytest.fixture(scope="module")
def floors():
    return json.loads(drift_eval.THRESHOLDS_PATH.read_text())


def test_pinned_sample_is_verified(tmp_path):
    bars = drift_eval.load_bars()
    assert len(bars) == 1000
    assert drift_eval.utc(bars[0]) == "2025-12-01T09:00:00+00:00"
    copy_path = tmp_path / "bars.json"
    copy_path.write_text(json.dumps(bars[:-1]))
    with pytest.raises(ValueError, match="SHA-256"):
        drift_eval.load_bars(copy_path)


@pytest.mark.parametrize(
    ("kind", "size"),
    [("volatility_scale", 2.0), ("volume_scale", 3.0), ("trend_sigma", 1.0)],
)
def test_injections_change_only_their_feature(kind, size):
    rows = [
        (0.01, 0.01, math.log1p(100.0), 0.02),
        (-0.02, 0.02, math.log1p(50.0), 0.03),
    ]
    out = drift_eval.inject(rows, kind, size, sigma=0.005, rng=random.Random(0))
    for (ret, abs_ret, vol, rng_), (r0, _, v0, g0) in zip(out, rows, strict=True):
        assert abs_ret == abs(ret)
        if kind == "volatility_scale":
            assert (ret, rng_, vol) == pytest.approx((r0 * size, g0 * size, v0))
        elif kind == "volume_scale":
            assert math.expm1(vol) == pytest.approx(math.expm1(v0) * size)
            assert (ret, rng_) == (r0, g0)
        else:
            assert ret == pytest.approx(r0 + size * 0.005)
            assert (vol, rng_) == (v0, g0)


def test_stale_injection_freezes_the_requested_share():
    rows = [(0.01, 0.01, 5.0, 0.02)] * 100
    out = drift_eval.inject(rows, "stale_fraction", 0.2, 0.0, random.Random(1))
    assert sum(row == (0.0, 0.0, 0.0, 0.0) for row in out) == 20
    with pytest.raises(ValueError, match="Unknown"):
        drift_eval.inject(rows, "nonsense", 1.0, 0.0, random.Random(1))


def test_hourly_reports_share_the_forecast_report_schema():
    bars = drift_eval.load_bars()
    forecaster = drift_eval.ar1(0.0, 0.0)
    result = drift_eval.build_report(bars, "naive_like", forecaster)
    assert result["split"]["test_rows"] == 500
    # An intercept-only AR(1) with zero drift *is* the last close.
    assert result["test_metrics"]["ridge_ar1"]["mae"] == pytest.approx(
        result["test_metrics"]["last_close"]["mae"]
    )
    stale = drift_eval.ar1(0.0, 0.0, lag=2)
    logs = [math.log(b["close"]) for b in bars]
    assert stale(logs, 600) == pytest.approx(bars[597]["close"])


def test_evaluation_passes_its_gate(report, floors):
    assert drift_eval.apply_gate(report, floors) == []
    drift = report["drift"]
    # The i.i.d. textbook thresholds alarm far more often on same-regime windows.
    assert (
        drift["false_alarm_rate"]["textbook"]
        > 5 * drift["false_alarm_rate"]["calibrated"]
    )
    life = report["lifecycle"]
    assert life["steps"][-1]["production_after"] == "drift_v1"
    assert life["tampering_detected"] is True


def test_gate_reports_each_regression(report, floors):
    broken = copy.deepcopy(report)
    broken["drift"]["false_alarm_rate"]["calibrated"] = 0.2
    broken["drift"]["detection_rate"]["volatility_scale=2"]["calibrated"] = 0.1
    broken["performance"]["clean"]["holdout_false_alarms"] = 1
    broken["performance"]["faults"]["bias_sigma=1"]["detected"] = 1
    broken["performance"]["faults"]["bias_sigma=2"]["max_delay_bars"] = 99
    broken["lifecycle"]["steps"][1]["approved"] = True
    broken["lifecycle"]["steps"][-1]["rolled_back_to"] = None
    broken["lifecycle"]["tampering_detected"] = False
    failures = drift_eval.apply_gate(broken, floors)
    assert len(failures) == 8


def test_evaluation_is_deterministic(report):
    again = drift_eval.run(benchmark_enabled=False)
    assert json.dumps(again, sort_keys=True) == json.dumps(report, sort_keys=True)


def test_markdown_and_comment(report, tmp_path):
    text = drift_eval.markdown({**report, "gate": {"failures": []}})
    assert "SEMI-SYNTHETIC" in text and "**Gate:** passed" in text
    (tmp_path / "report.md").write_text(text)
    (tmp_path / "report.json").write_text(
        json.dumps({**report, "gate": {"failures": ["x below y"]}})
    )
    (tmp_path / "eval.log").write_text("line\n" * 100 + "GATE FAILURE: x below y\n")
    comment = build_comment(
        tmp_path,
        {
            "OUTCOME_1_TESTS": "success",
            "OUTCOME_2_EVAL_GATE": "failure",
            "HEAD_SHA": "abc1234def",
        },
    )
    assert comment.startswith(MARKER)
    assert "evaluation: failed" in comment
    assert "GATE FAILURE: x below y" in comment  # log tail included on failure
    assert "- x below y" in comment
    assert "`abc1234`" in comment


def test_main_writes_outputs(tmp_path, monkeypatch):
    monkeypatch.setattr(
        drift_eval, "run", lambda benchmark_enabled=True: {"stub": True}
    )
    monkeypatch.setattr(drift_eval, "apply_gate", lambda report, floors: [])
    monkeypatch.setattr(drift_eval, "markdown", lambda report: "ok\n")
    output, md = tmp_path / "r.json", tmp_path / "r.md"
    assert (
        drift_eval.main(["--gate", "--output", str(output), "--markdown", str(md)]) == 0
    )
    assert json.loads(output.read_text())["gate"]["failures"] == []
    monkeypatch.setattr(drift_eval, "apply_gate", lambda report, floors: ["bad"])
    assert drift_eval.main(["--gate"]) == 1


# -- read-only API ------------------------------------------------------------


def test_model_ops_api_is_fail_closed(monkeypatch, tmp_path):
    app = FastAPI()
    app.include_router(router)
    client = TestClient(app)
    monkeypatch.delenv("SENTINANCE_MODEL_REGISTRY_DIR", raising=False)
    assert client.get("/api/v1/model-ops/registry").status_code == 503
    monkeypatch.setenv("SENTINANCE_MODEL_REGISTRY_DIR", str(tmp_path / "absent"))
    assert client.get("/api/v1/model-ops/registry").status_code == 503
    assert not (tmp_path / "absent").exists()

    bars = drift_eval.load_bars()
    registry = ModelRegistry(tmp_path)
    version = registry.register(
        drift_eval.build_report(bars, "naive_like", drift_eval.ar1(0.0, 0.0)),
        actor="ci",
    )
    assert registry.promote(
        version, PromotionPolicy(), actor="ci", drift_status="ok"
    ).approved
    monkeypatch.setenv("SENTINANCE_MODEL_REGISTRY_DIR", str(tmp_path))
    body = client.get("/api/v1/model-ops/registry").json()
    assert body["production"] == version
    assert body["audit"] == {
        "events": 3,
        "versions": 1,
        "production": version,
        "verified": True,
    }
    registry.audit_path.write_text(
        registry.audit_path.read_text().replace("ci", "xx", 1)
    )
    assert client.get("/api/v1/model-ops/registry").status_code == 503


def test_main_api_registers_model_ops_route():
    pytest.importorskip("google.api_core")
    from main import app

    assert "/api/v1/model-ops/registry" in app.openapi()["paths"]


def test_benchmark_reports_timings():
    from drift_monitor import DriftMonitor

    bars = drift_eval.load_bars()
    monitor = DriftMonitor(bars[:500], window=drift_eval.WINDOW)
    result = drift_eval.benchmark(bars, monitor, drift_eval.ar1(0.0, 0.0))
    assert result["drift_assess_ms"]["runs"] == 50
    assert 0 < result["drift_assess_ms"]["p50"] <= result["drift_assess_ms"]["p95"]
    assert result["performance_updates_per_second"] > 0
    assert "Machine-dependent" in result["note"]


def test_comment_summarises_junit_and_coverage(tmp_path):
    (tmp_path / "junit.xml").write_text(
        '<testsuites><testsuite tests="5" failures="1" errors="0" skipped="1"/></testsuites>'
    )
    (tmp_path / "coverage.xml").write_text('<coverage line-rate="0.955"/>')
    comment = build_comment(tmp_path, {"OUTCOME_1_TESTS": "success"})
    assert "3 passed, 1 failed, 0 errors, 1 skipped" in comment
    assert "95.5% line coverage" in comment
    assert "evaluation: passed" in comment
