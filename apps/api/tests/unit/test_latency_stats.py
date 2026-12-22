"""Percentiles and Prometheus histogram maths used by the latency benchmark."""

import math

import pytest
from prometheus_client import CollectorRegistry, Histogram, generate_latest

from latency_bench.stats import (
    EMPTY_HISTOGRAM,
    counter_value,
    histogram_quantile,
    parse_histograms,
    percentile,
    summarize_ms,
)


def test_nearest_rank_percentile_returns_observed_samples():
    values = list(range(1, 101))  # 1..100
    assert percentile(values, 0.50) == 50
    assert percentile(values, 0.95) == 95
    assert percentile(values, 0.99) == 99
    assert percentile(values, 1.0) == 100
    # Small samples: p99 of 10 values is the maximum, not an interpolation.
    assert percentile([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0], 0.99) == 10.0
    assert percentile([7.0], 0.5) == 7.0


@pytest.mark.parametrize("q", [0.0, -0.1, 1.01])
def test_percentile_rejects_bad_quantiles(q):
    with pytest.raises(ValueError):
        percentile([1.0, 2.0], q)


def test_percentile_rejects_empty_samples():
    with pytest.raises(ValueError):
        percentile([], 0.5)


def test_summary_is_in_milliseconds_and_sorted_internally():
    summary = summarize_ms([0.003, 0.001, 0.002, 0.010])
    assert summary["count"] == 4
    assert summary["p50"] == 2.0
    assert summary["p99"] == 10.0
    assert summary["max"] == 10.0
    assert summary["mean"] == 4.0
    assert summarize_ms([]) == {"count": 0}


def _registry_text(observations: list[float], labels: dict[str, str]) -> str:
    registry = CollectorRegistry()
    hist = Histogram(
        "demo_duration_seconds",
        "demo",
        list(labels),
        buckets=(0.001, 0.005, 0.01, 0.1),
        registry=registry,
    )
    for value in observations:
        hist.labels(**labels).observe(value)
    return generate_latest(registry).decode()


def test_parses_real_prometheus_client_output():
    text = _registry_text(
        [0.0005, 0.002, 0.002, 0.007, 0.05, 2.0], {"endpoint": "/x/{id}"}
    )
    series = parse_histograms(text, "demo_duration_seconds")
    hist = series[(("endpoint", "/x/{id}"),)]
    assert hist.count == 6
    assert hist.total == pytest.approx(2.0615)
    assert hist.buckets == (
        (0.001, 1.0),
        (0.005, 3.0),
        (0.01, 4.0),
        (0.1, 5.0),
        (math.inf, 6.0),
    )
    # Other families in the same text are ignored.
    assert parse_histograms(text, "other_metric") == {}


def test_label_values_with_braces_and_quotes_are_parsed():
    text = (
        'm_bucket{endpoint="/a/{b}",method="GET",le="0.5"} 2\n'
        'm_bucket{endpoint="/a/{b}",method="GET",le="+Inf"} 3\n'
        'm_count{endpoint="/a/{b}",method="GET"} 3\n'
        'm_sum{endpoint="/a/{b}",method="GET"} 1.25\n'
    )
    hist = parse_histograms(text, "m")[(("endpoint", "/a/{b}"), ("method", "GET"))]
    assert hist.count == 3 and hist.total == 1.25


def test_histogram_quantile_matches_promql_interpolation():
    text = _registry_text([0.0005, 0.002, 0.002, 0.007, 0.05, 2.0], {"e": "x"})
    hist = parse_histograms(text, "demo_duration_seconds")[(("e", "x"),)]
    # rank 3 of 6 falls in (0.001, 0.005], which holds samples 2..3:
    # 0.001 + 0.004 * (3 - 1) / 2 = 0.005
    assert histogram_quantile(0.5, hist) == pytest.approx(0.005)
    # rank 4.5 falls in (0.01, 0.1], one sample: 0.01 + 0.09 * 0.5
    assert histogram_quantile(0.75, hist) == pytest.approx(0.055)
    # Rank in the +Inf bucket returns the highest finite bound, as PromQL does.
    assert histogram_quantile(0.99, hist) == pytest.approx(0.1)


def test_histogram_delta_between_scrapes():
    before = parse_histograms(
        _registry_text([0.002], {"e": "x"}), "demo_duration_seconds"
    )
    after = parse_histograms(
        _registry_text([0.002, 0.007, 0.007], {"e": "x"}), "demo_duration_seconds"
    )
    delta = after[(("e", "x"),)].minus(before[(("e", "x"),)])
    assert delta.count == 2
    assert dict(delta.buckets)[0.005] == 0.0
    assert dict(delta.buckets)[0.01] == 2.0
    assert histogram_quantile(0.5, delta) == pytest.approx(0.0075)


def test_empty_and_malformed_histograms():
    assert EMPTY_HISTOGRAM.count == 0
    with pytest.raises(ValueError):
        histogram_quantile(0.5, EMPTY_HISTOGRAM)
    text = _registry_text([], {"e": "x"})
    hist = parse_histograms(text, "demo_duration_seconds")
    # prometheus_client only emits labelled series once observed.
    assert hist == {}


def test_counter_value_reads_unlabelled_samples_only():
    text = '# TYPE x_total counter\nx_total{kind="a"} 9\nx_total 3.0\nx_created 1.7e9\n'
    assert counter_value(text, "x_total") == 3.0
    assert counter_value(text, "missing_total") is None
