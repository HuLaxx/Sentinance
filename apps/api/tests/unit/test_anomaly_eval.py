"""Tests for the labelled anomaly-detection evaluation and its PR comment."""

import copy
import itertools
import json
import math

import pytest

from evals import anomaly_eval as ev
from evals.anomaly_eval_comment import MARKER, build_comment
from online_anomaly import HOURLY_BAR_CONFIG


@pytest.fixture(scope="module")
def sample():
    return ev.load_sample()


@pytest.fixture(scope="module")
def report():
    return ev.run_evaluation(include_benchmark=False)


# ------------------------------------------------------------------- data
def test_sample_is_pinned_and_hourly(sample):
    assert len(sample) == 1000
    gaps = {
        b - a for a, b in zip(sample.timestamps, sample.timestamps[1:], strict=False)
    }
    assert gaps == {3600.0}


def test_tampered_sample_is_refused(tmp_path):
    rows = json.loads(ev.DATA_PATH.read_text())
    rows[10]["close"] *= 1.01
    tampered = tmp_path / "btc.json"
    tampered.write_text(json.dumps(rows))
    with pytest.raises(ValueError, match="does not match pinned"):
        ev.load_sample(tampered)


# -------------------------------------------------------------- injection
def test_injection_is_deterministic_and_well_formed(sample):
    test = sample.window(ev.SPLIT, len(sample))
    first, events = ev.inject(test, 1234)
    second, events_again = ev.inject(test, 1234)
    assert first == second and events == events_again
    assert len(events) >= 5
    starts = [e.start for e in events]
    assert starts[0] >= ev.FIRST_EVENT
    assert all(b - a >= ev.EVENT_GAP for a, b in itertools.pairwise(starts))
    assert all(e.window[1] <= len(test) for e in events)
    assert {e.kind for e in ev.inject(test, 1)[1] + ev.inject(test, 2)[1]} <= set(
        ev.SPAN
    )
    # Bars before the first injection are untouched.
    cut = starts[0]
    assert first.prices[:cut] == pytest.approx(test.prices[:cut])
    assert first.volumes[:cut] == test.volumes[:cut]


def test_injected_magnitudes_are_relative_to_local_volatility(sample):
    test = sample.window(ev.SPLIT, len(sample))
    for seed in range(5):
        injected, events = ev.inject(test, seed)
        for event in events:
            i = event.start
            before = math.log(test.prices[i] / test.prices[i - 1])
            after = math.log(injected.prices[i] / injected.prices[i - 1])
            if event.kind in {"price_spike", "price_jump"}:
                returns = [
                    math.log(b / a)
                    for a, b in zip(
                        test.prices[i - 49 : i - 1],
                        test.prices[i - 48 : i],
                        strict=True,
                    )
                ]
                sigma = ev.statistics.pstdev(returns)
                assert abs(after - before) == pytest.approx(
                    event.magnitude * sigma, rel=1e-3
                )
            if event.kind == "volume_burst":
                assert injected.volumes[i] == pytest.approx(
                    test.volumes[i] * event.magnitude, rel=1e-4
                )  # magnitude is recorded to 4 decimals


# ----------------------------------------------------------------- scoring
def test_scoring_is_type_aware():
    events = [ev.Event("price_spike", 10, 6.0), ev.Event("volatility_shift", 100, 3.0)]
    alarms = [
        (10, "return_shock"),  # detects the spike
        (11, "return_shock"),  # its reversal, inside the window: true
        (
            120,
            "volume_burst",
        ),  # coincidental volume alarm in a volatility window: false
        (130, "volatility_regime_shift"),  # detects the shift after 30 bars
        (400, "return_shock"),  # outside every window: false
    ]
    total, per_type, delays = ev.score(alarms, events)
    assert (total.alarms, total.true_alarms, total.events, total.detected) == (
        5,
        3,
        2,
        2,
    )
    assert total.precision == pytest.approx(0.6)
    assert total.recall == 1.0
    assert total.f1 == pytest.approx(0.75)
    assert delays["price_spike"] == [0] and delays["volatility_shift"] == [30]
    assert per_type["volume_burst"].events == 0


def test_a_volume_alarm_does_not_count_as_detecting_a_price_jump():
    total, per_type, _ = ev.score(
        [(50, "volume_burst")], [ev.Event("price_jump", 50, 7.0)]
    )
    assert total.detected == 0 and total.true_alarms == 0
    assert per_type["price_jump"].recall == 0.0


def test_empty_tally_scores_zero():
    assert (
        ev.Tally().f1 == 0.0
        and ev.Tally().precision == 0.0
        and ev.Tally().recall == 0.0
    )


# ----------------------------------------------------- end-to-end results
def test_calibration_matches_the_thresholds_the_api_uses(report):
    calibrated = report["calibration"]["online"]
    assert calibrated["return_z"] == HOURLY_BAR_CONFIG.return_z
    assert calibrated["volume_z"] == HOURLY_BAR_CONFIG.volume_z
    assert calibrated["cusum_threshold"] == HOURLY_BAR_CONFIG.cusum_threshold


def test_committed_thresholds_pass_and_online_beats_every_comparator(report):
    thresholds = json.loads(ev.THRESHOLDS_PATH.read_text())
    assert ev.apply_gate(report, thresholds) == []
    results = report["results"]
    assert results["online"]["f1"] > results["static_z"]["f1"]
    assert results["online"]["f1"] > results["online_unclipped"]["f1"]
    assert results["online"]["f1"] > results["heuristic"]["f1"]
    assert report["dataset"]["labels"].startswith("SEMI-SYNTHETIC")


def test_evaluation_is_reproducible(report):
    again = ev.run_evaluation(include_benchmark=False)
    assert again == report


def test_gate_reports_each_breach(report):
    thresholds = json.loads(ev.THRESHOLDS_PATH.read_text())
    broken = copy.deepcopy(report)
    online = broken["results"]["online"]
    online.update(f1=0.1, precision=0.1, clean_alarms_per_1000_bars=99.0)
    online["recall_by_type"]["volume_burst"] = 0.0
    broken["online_beats_heuristic_seeds"] = 0
    broken["benchmark"] = {"ticks_per_s": 10}
    failures = ev.apply_gate(broken, thresholds)
    joined = "\n".join(failures)
    for fragment in (
        "online F1",
        "precision",
        "volume_burst",
        "margin",
        "clean-data alarms",
        "seeds",
        "throughput",
    ):
        assert fragment in joined


def test_real_data_alarms_are_listed_largest_first(report):
    alarms = report["real_data_top_alarms"]
    assert alarms, "expected at least one alarm on the real sample"
    scores = [abs(a["score"]) for a in alarms]
    assert scores == sorted(scores, reverse=True)
    assert all(a["time_utc"].endswith("+00:00") for a in alarms)


def test_markdown_labels_the_data_honestly(report):
    text = ev.to_markdown(report)
    assert "semi-synthetic" in text
    assert "| online |" in text and "| heuristic |" in text


def test_benchmark_runs_on_synthetic_ticks():
    bench = ev.benchmark(symbols=3, ticks_per_symbol=200)
    assert bench["ticks"] == 600
    assert bench["ticks_per_s"] > 0
    assert bench["update_us_p50"] <= bench["update_us_p99"]
    assert "SYNTHETIC" in bench["data"]


def test_cli_writes_report_and_gates(tmp_path, monkeypatch):
    monkeypatch.setattr(ev, "run_evaluation", lambda include_benchmark: _tiny_report())
    out, md = tmp_path / "r.json", tmp_path / "r.md"
    assert ev.main(["--gate", "--output", str(out), "--markdown", str(md)]) == 1
    written = json.loads(out.read_text())
    assert written["gate"]["failures"] and written["gate"]["enforced"] is True
    assert "Gate:** failed" in md.read_text()
    assert ev.main(["--output", str(out)]) == 0  # not enforced without --gate


def _tiny_report():
    result = {
        "precision": 0.1,
        "precision_excluding_base_series_alarms": 0.1,
        "recall": 0.1,
        "f1": 0.1,
        "f1_seed_mean": 0.1,
        "f1_seed_std": 0.0,
        "recall_by_type": dict.fromkeys(ev.SPAN, 0.1),
        "delay_bars_median_by_type": dict.fromkeys(ev.SPAN, 1),
        "delay_bars_p90_by_type": dict.fromkeys(ev.SPAN, 1),
        "clean_alarms_per_1000_bars": 1.0,
    }
    return {
        "dataset": {
            "bars": 1000,
            "first_bar_utc": "2025-12-01T09:00:00+00:00",
            "last_bar_utc": "2026-01-12T00:00:00+00:00",
            "sha256": ev.DATA_SHA256,
            "calibration_bars": [0, 500],
            "test_bars": [500, 1000],
        },
        "calibration": {
            "online": {"return_z": 7.0, "volume_z": 3.0, "cusum_threshold": 24.0},
            "static_z": {"return_z": 6.0, "volume_z": 3.0},
        },
        "results": {"online": result, "heuristic": dict(result)},
        "online_beats_heuristic_seeds": 0,
        "seeds": 40,
    }


# ----------------------------------------------------------------- comment
def test_comment_includes_log_tail_only_for_failed_steps(tmp_path):
    (tmp_path / "eval.log").write_text(
        "\n".join(f"line {i}" for i in range(200)) + "\n```"
    )
    (tmp_path / "tests.log").write_text("tests fine")
    (tmp_path / "report.md").write_text("### Anomaly detection: labelled evaluation\n")
    (tmp_path / "report.json").write_text(
        json.dumps({"gate": {"failures": ["online F1 0.1"]}})
    )
    (tmp_path / "junit.xml").write_text(
        '<testsuite tests="10" failures="1" errors="0" skipped="0"/>'
    )
    (tmp_path / "coverage.xml").write_text('<coverage line-rate="0.93"/>')
    comment = build_comment(
        tmp_path,
        {
            "OUTCOME_1_TESTS": "success",
            "OUTCOME_2_EVAL_GATE": "failure",
            "OUTCOME_3_REPEAT": "",
            "HEAD_SHA": "abcdef1234",
            "RUN_URL": "https://example.invalid/run",
        },
    )
    assert comment.startswith(MARKER)
    assert "evaluation: failed" in comment
    assert "9 passed, 1 failed" in comment and "93.0% line coverage" in comment
    assert "- online F1 0.1" in comment
    assert "eval.log: last lines" in comment and "line 199" in comment
    assert "line 100" not in comment  # only the tail
    assert "tests.log: last lines" not in comment
    assert "| repeat | skipped |" in comment
    assert comment.count("```") == 2  # fences in the log are neutralised


def test_comment_passes_cleanly(tmp_path):
    comment = build_comment(tmp_path, {"OUTCOME_1_TESTS": "success"})
    assert "evaluation: passed" in comment and "last lines" not in comment
