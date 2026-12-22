"""Run the API latency benchmark against a running server and gate it.

For each scenario: check one request succeeds, warm up, then run open-loop
steps at each target rate and one closed-loop step for peak throughput.
Around every step, ``/metrics`` is scraped so the server's own latency
histogram for that route can be reconciled with what the client saw: every
response the client received must be counted by the server exactly once.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import platform
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from latency_bench.http1 import Http1Pool
from latency_bench.loadgen import make_client, run_closed_loop, run_open_loop
from latency_bench.stats import (
    EMPTY_HISTOGRAM,
    Histogram,
    counter_value,
    histogram_quantile,
    parse_histograms,
)

METRIC = "sentinance_http_request_duration_seconds"
GC_METRIC = "sentinance_gc_pause_seconds"
LAG_METRIC = "sentinance_event_loop_lag_seconds"
DB_CONNECT_METRIC = "sentinance_db_connections_opened_total"
SETTLE_S = 0.1


def utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


@dataclass(frozen=True)
class Scenario:
    name: str
    path: str
    route: str  # route template label in the server histogram
    description: str


SCENARIOS: tuple[Scenario, ...] = (
    Scenario(
        "health_live",
        "/health/live",
        "/health/live",
        "Framework floor: async handler, no I/O",
    ),
    Scenario(
        "market_events",
        "/api/v1/market-events?symbol=BTCUSDT&limit=20",
        "/api/v1/market-events",
        "Async PostgreSQL read: latest 20 of the seeded ledger rows for one symbol",
    ),
    Scenario(
        "forecast_evidence",
        "/api/v1/forecast-evidence",
        "/api/v1/forecast-evidence",
        "Sync handler in the threadpool: SHA-256 check of a pinned report, "
        "then the offline LangGraph evidence workflow",
    ),
)


async def scrape(client: Http1Pool, base_url: str) -> str:
    status, body = await client.get(f"{base_url}/metrics")
    if status != 200:
        raise RuntimeError(f"/metrics returned {status}")
    return body.decode("utf-8")


def route_histogram(text: str, route: str) -> Histogram:
    series = parse_histograms(text, METRIC)
    return series.get((("endpoint", route), ("method", "GET")), EMPTY_HISTOGRAM)


def _delta(before: Histogram, after: Histogram) -> Histogram:
    return after.minus(before) if before.buckets else after


def max_bucket_bound(delta: Histogram) -> float | None:
    """Smallest bucket bound holding every observation: an upper bound on max."""
    if delta.count <= 0:
        return None
    for bound, cumulative in delta.buckets:
        if cumulative >= delta.count:
            return bound
    return None


def _finite_ms(bound: float | None) -> float | None:
    """Bucket bound in ms; None if empty or beyond the last finite bucket."""
    if bound is None or math.isinf(bound):
        return None
    return bound * 1000.0


def runtime_view(before_text: str, after_text: str) -> dict[str, Any]:
    """GC, event-loop and connection-pool activity between two scrapes."""
    view: dict[str, Any] = {}
    gen2 = (("generation", "2"),)
    gc_before = parse_histograms(before_text, GC_METRIC).get(gen2, EMPTY_HISTOGRAM)
    gc_after = parse_histograms(after_text, GC_METRIC).get(gen2, EMPTY_HISTOGRAM)
    if gc_after.buckets:
        gc_delta = _delta(gc_before, gc_after)
        view["gc_gen2_pauses"] = int(gc_delta.count)
        view["gc_gen2_ms"] = round(gc_delta.total * 1000.0, 1)
        view["gc_gen2_max_le_ms"] = _finite_ms(max_bucket_bound(gc_delta))
    lag_before = parse_histograms(before_text, LAG_METRIC).get((), EMPTY_HISTOGRAM)
    lag_after = parse_histograms(after_text, LAG_METRIC).get((), EMPTY_HISTOGRAM)
    if lag_after.buckets:
        view["loop_lag_max_le_ms"] = _finite_ms(
            max_bucket_bound(_delta(lag_before, lag_after))
        )
    opened_before = counter_value(before_text, DB_CONNECT_METRIC)
    opened_after = counter_value(after_text, DB_CONNECT_METRIC)
    if opened_after is not None:
        view["db_connections_opened"] = int(opened_after - (opened_before or 0.0))
    return view


def server_view(before: Histogram, after: Histogram) -> dict[str, Any]:
    delta = _delta(before, after)
    view: dict[str, Any] = {"count": int(delta.count)}
    if delta.count > 0:
        for name, q in (("p50", 0.5), ("p95", 0.95), ("p99", 0.99)):
            value = histogram_quantile(q, delta)
            view[f"{name}_ms_estimate"] = (
                None if value is None else round(value * 1000.0, 3)
            )
        view["mean_ms"] = round(delta.total / delta.count * 1000.0, 3)
    return view


async def run_step(
    client: Http1Pool,
    metrics_client: Http1Pool,
    base_url: str,
    scenario: Scenario,
    *,
    rate: float | None,
    concurrency: int,
    duration_s: float,
) -> dict[str, Any]:
    url = base_url + scenario.path
    window_start = utc_now()
    # The server records a request just after its last byte is sent, so a
    # scrape straight after the previous step can miss its final requests.
    await asyncio.sleep(SETTLE_S)
    before = await scrape(metrics_client, base_url)
    if rate is None:
        result = await run_closed_loop(
            client, url, concurrency=concurrency, duration_s=duration_s
        )
    else:
        result = await run_open_loop(
            client, url, rate=rate, duration_s=duration_s, max_in_flight=concurrency
        )
    await asyncio.sleep(SETTLE_S)
    after = await scrape(metrics_client, base_url)
    summary = result.summary()
    server = server_view(
        route_histogram(before, scenario.route), route_histogram(after, scenario.route)
    )
    server.update(runtime_view(before, after))
    summary["server"] = server
    summary["reconciled"] = server["count"] == summary["responses"]
    summary["window_utc"] = [window_start, utc_now()]
    return summary


async def benchmark(
    base_url: str,
    scenarios: list[Scenario],
    rates: list[float],
    *,
    duration_s: float,
    warmup_s: float,
    max_in_flight: int,
    closed_concurrency: int,
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    async with (
        make_client(base_url, max_in_flight) as client,
        make_client(base_url, 2) as metrics_client,
    ):
        for scenario in scenarios:
            status, body = await client.get(base_url + scenario.path)
            if status != 200:
                raise RuntimeError(f"{scenario.name}: {status} {body[:300]!r}")
            if warmup_s > 0:
                await run_open_loop(
                    client,
                    base_url + scenario.path,
                    rate=min(rates),
                    duration_s=warmup_s,
                    max_in_flight=max_in_flight,
                )
            steps = []
            for rate in rates:
                steps.append(
                    await run_step(
                        client,
                        metrics_client,
                        base_url,
                        scenario,
                        rate=rate,
                        concurrency=max_in_flight,
                        duration_s=duration_s,
                    )
                )
            steps.append(
                await run_step(
                    client,
                    metrics_client,
                    base_url,
                    scenario,
                    rate=None,
                    concurrency=closed_concurrency,
                    duration_s=duration_s,
                )
            )
            results.append(
                {
                    "scenario": scenario.name,
                    "path": scenario.path,
                    "route": scenario.route,
                    "description": scenario.description,
                    "steps": steps,
                }
            )
    return results


def sustained_rate(steps: list[dict[str, Any]], p99_limit_ms: float) -> float | None:
    """Highest open-loop rate met with no errors, >= 95% of target and p99 in limit."""
    best: float | None = None
    for step in steps:
        if step["mode"] != "open":
            continue
        ok = (
            step["errors"] == 0
            and step["achieved_rps"] >= 0.95 * step["target_rps"]
            and step["latency_ms"]["p99"] <= p99_limit_ms
        )
        if ok and (best is None or step["target_rps"] > best):
            best = step["target_rps"]
    return best


def evaluate_gate(
    results: list[dict[str, Any]], slo: dict[str, Any]
) -> tuple[bool, list[str]]:
    """Check results against the SLO file; return (passed, findings)."""
    findings: list[str] = []
    by_name = {r["scenario"]: r for r in results}
    for objective in slo.get("objectives", []):
        name, rate = objective["scenario"], float(objective["rate"])
        scenario = by_name.get(name)
        step = None
        if scenario is not None:
            step = next(
                (
                    s
                    for s in scenario["steps"]
                    if s["mode"] == "open" and float(s["target_rps"]) == rate
                ),
                None,
            )
        if step is None:
            findings.append(f"FAIL {name}@{rate:g} rps: step was not run")
            continue
        label = f"{name}@{rate:g} rps"
        p99 = step["latency_ms"]["p99"]
        if p99 > objective["p99_ms"]:
            findings.append(f"FAIL {label}: p99 {p99} ms > {objective['p99_ms']} ms")
        if step["error_rate"] > objective.get("max_error_rate", 0.0):
            findings.append(
                f"FAIL {label}: error rate {step['error_rate']} ({step['error_kinds']})"
            )
        if step["achieved_rps"] < 0.95 * rate:
            findings.append(
                f"FAIL {label}: achieved {step['achieved_rps']} rps < 95% of target"
            )
        if step["generator_limited"]:
            findings.append(
                f"FAIL {label}: load generator fell behind "
                f"(dispatch lag p99 {step['dispatch_lag_ms']['p99']} ms)"
            )
        if not any(f.startswith(f"FAIL {label}") for f in findings):
            findings.append(f"PASS {label}: p99 {p99} ms <= {objective['p99_ms']} ms")
    if slo.get("require_reconciliation", True):
        for scenario in results:
            for step in scenario["steps"]:
                if not step["reconciled"]:
                    findings.append(
                        f"FAIL {scenario['scenario']} {step['mode']} "
                        f"{step['target_rps']}: server counted "
                        f"{step['server']['count']} requests, client got "
                        f"{step['responses']} responses"
                    )
    passed = not any(f.startswith("FAIL") for f in findings)
    return passed, findings


def _fmt(value: object) -> str:
    if value is None:
        return "–"
    if isinstance(value, float):
        return f"{value:,.2f}"
    return str(value)


def _gc_cell(server: dict[str, Any]) -> str:
    if "gc_gen2_pauses" not in server:
        return "–"
    return f"{server['gc_gen2_pauses']} / {server['gc_gen2_ms']:,.1f}"


def render_markdown(report: dict[str, Any]) -> str:
    env = report["environment"]
    lines = [
        (
            "| Scenario | Mode | Target rps | Achieved rps | p50 ms | p95 ms | p99 ms "
            "| max ms | Errors | Server p99 ms (est.) | Reconciled "
            "| GC gen-2 pauses (n / ms) | Loop lag max ≤ ms | New DB conns |"
        ),
        (
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- "
            "| ---: | ---: | ---: |"
        ),
    ]
    for scenario in report["results"]:
        for step in scenario["steps"]:
            latency = step["latency_ms"]
            mode = (
                "open" if step["mode"] == "open" else f"closed ×{step['concurrency']}"
            )
            lines.append(
                f"| `{scenario['scenario']}` | {mode} | {_fmt(step['target_rps'])} "
                f"| {_fmt(step['achieved_rps'])} | {_fmt(latency['p50'])} "
                f"| {_fmt(latency['p95'])} | {_fmt(latency['p99'])} "
                f"| {_fmt(latency['max'])} | {step['errors']} "
                f"| {_fmt(step['server'].get('p99_ms_estimate'))} "
                f"| {'yes' if step['reconciled'] else 'NO'} "
                f"| {_gc_cell(step['server'])} "
                f"| {_fmt(step['server'].get('loop_lag_max_le_ms'))} "
                f"| {_fmt(step['server'].get('db_connections_opened'))} |"
            )
    sustained = ", ".join(
        f"`{name}` {_fmt(rate)} rps" for name, rate in report["sustained_rps"].items()
    )
    gate = report.get("gate")
    out = [
        (
            "Synthetic data on one machine: the load generator and the server share "
            f"the CPU. {env['cpu_count']} CPUs, Python {env['python']}, "
            f"{env['server']}."
        ),
        "",
        "\n".join(lines),
        "",
        (
            "Highest open-loop rate held with 0 errors and p99 ≤ "
            f"{report['sustained_p99_limit_ms']} ms: {sustained}."
        ),
    ]
    if gate is not None:
        out += [
            "",
            f"**Gate: {'passed' if gate['passed'] else 'FAILED'}**",
            "",
            *[f"- {finding}" for finding in gate["findings"]],
        ]
    return "\n".join(out) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Sentinance API latency benchmark")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--rates", default="50,100,200,400")
    parser.add_argument("--duration", type=float, default=15.0)
    parser.add_argument("--warmup", type=float, default=3.0)
    parser.add_argument("--max-in-flight", type=int, default=64)
    parser.add_argument("--closed-concurrency", type=int, default=16)
    parser.add_argument("--scenarios", default=",".join(s.name for s in SCENARIOS))
    parser.add_argument("--server-description", default="uvicorn, 1 worker")
    parser.add_argument("--sustained-p99-ms", type=float, default=100.0)
    parser.add_argument("--slo", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--markdown", type=Path)
    args = parser.parse_args()

    wanted = [name.strip() for name in args.scenarios.split(",") if name.strip()]
    known = {s.name: s for s in SCENARIOS}
    unknown = [name for name in wanted if name not in known]
    if unknown:
        parser.error(f"unknown scenarios: {unknown}")
    rates = [float(r) for r in args.rates.split(",")]

    results = asyncio.run(
        benchmark(
            args.base_url.rstrip("/"),
            [known[name] for name in wanted],
            rates,
            duration_s=args.duration,
            warmup_s=args.warmup,
            max_in_flight=args.max_in_flight,
            closed_concurrency=args.closed_concurrency,
        )
    )
    report: dict[str, Any] = {
        "synthetic": True,
        "environment": {
            "cpu_count": os.cpu_count(),
            "python": platform.python_version(),
            "platform": platform.platform(),
            "server": args.server_description,
            "commit": os.getenv("GITHUB_SHA"),
        },
        "config": {
            "rates": rates,
            "duration_s": args.duration,
            "warmup_s": args.warmup,
            "max_in_flight": args.max_in_flight,
            "closed_concurrency": args.closed_concurrency,
        },
        "results": results,
        "sustained_p99_limit_ms": args.sustained_p99_ms,
        "sustained_rps": {
            r["scenario"]: sustained_rate(r["steps"], args.sustained_p99_ms)
            for r in results
        },
    }
    passed = True
    if args.slo is not None:
        slo = json.loads(args.slo.read_text())
        passed, findings = evaluate_gate(results, slo)
        report["gate"] = {"passed": passed, "findings": findings, "slo": slo}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    markdown = render_markdown(report)
    if args.markdown is not None:
        args.markdown.write_text(markdown)
    sys.stdout.write(markdown)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
