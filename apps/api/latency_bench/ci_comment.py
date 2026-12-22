"""Compose the pull-request comment for the latency benchmark workflow.

Reads the artifacts in a report directory and the step outcomes from the
environment (``OUTCOME_<STEP>=success|failure|skipped``). On any failure the
comment carries the tail of each log, because the Actions logs themselves are
not readable from where the PR is reviewed.
"""

from __future__ import annotations

import json
import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

LOGS = (
    "tests.log",
    "seed.log",
    "compare.log",
    "bench.log",
    "uvicorn.log",
    "control_gc_freeze_off.log",
    "uvicorn_gc_off.log",
    "control_lazy_pool.log",
    "uvicorn_lazy_pool.log",
)
CONTROLS = (
    ("gc_freeze_off", "GC heap freeze off (`SENTINANCE_GC_FREEZE=0`)"),
    (
        "lazy_pool",
        "previous lazy pool (`DB_POOL_SIZE=10`, `DB_MAX_OVERFLOW=20`, no warm-up)",
    ),
)
TAIL_LINES = 60


def outcomes(env: dict[str, str]) -> dict[str, str]:
    """Step outcomes in key order; an ``OUTCOME_<n>_`` prefix only sets order."""
    result = {}
    for key, value in sorted(env.items()):
        if not key.startswith("OUTCOME_"):
            continue
        name = key.removeprefix("OUTCOME_")
        order, _, rest = name.partition("_")
        if order.isdigit() and rest:
            name = rest
        result[name.lower()] = value or "skipped"
    return result


def tail(path: Path, lines: int = TAIL_LINES) -> str:
    if not path.exists():
        return "(no log written)"
    content = path.read_text(errors="replace").splitlines()
    return "\n".join(content[-lines:]) or "(empty)"


def junit_summary(path: Path) -> str | None:
    if not path.exists():
        return None
    root = ET.parse(path).getroot()
    suites = [root] if root.tag == "testsuite" else list(root)
    total = sum(int(s.get("tests", 0)) for s in suites)
    failures = sum(int(s.get("failures", 0)) + int(s.get("errors", 0)) for s in suites)
    skipped = sum(int(s.get("skipped", 0)) for s in suites)
    passed = total - failures - skipped
    return f"{passed} passed, {failures} failed, {skipped} skipped"


def coverage_percent(path: Path) -> str | None:
    if not path.exists():
        return None
    rate = ET.parse(path).getroot().get("line-rate")
    return None if rate is None else f"{float(rate) * 100:.1f}%"


def load_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text())
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None


def details(summary: str, body: str) -> list[str]:
    return [
        f"<details><summary>{summary}</summary>",
        "",
        "```",
        body,
        "```",
        "",
        "</details>",
        "",
    ]


def step_windows(bench: dict[str, Any] | None) -> list[str]:
    """When each step ran and when its worst request was due."""
    if bench is None:
        return []
    rows = ["scenario           mode    rps  window (UTC)                 worst due at"]
    for scenario in bench.get("results", []):
        for step in scenario["steps"]:
            start, end = step.get("window_utc", ["?", "?"])
            rate = step["target_rps"]
            rows.append(
                f"{scenario['scenario']:<18} {step['mode']:<6} "
                f"{'-' if rate is None else f'{rate:g}':>5}  "
                f"{start[11:23]}–{end[11:23]}  "
                f"+{step.get('worst_due_at_s', '?')} s"
            )
    return details("Step windows and when the worst request was due", "\n".join(rows))


def compose(report_dir: Path, env: dict[str, str]) -> str:
    steps = outcomes(env)
    failed = [name for name, value in steps.items() if value == "failure"]
    status = "❌ failed" if failed else "✅ passed"
    lines = [
        f"### API latency benchmark: {status}",
        "",
        f"Commit `{env.get('HEAD_SHA', '?')[:7]}` · [workflow run]({env.get('RUN_URL', '')})",
        "",
        "| Step | Outcome |",
        "| --- | --- |",
        *[f"| {name.replace('_', ' ')} | {value} |" for name, value in steps.items()],
        "",
    ]
    tests = junit_summary(report_dir / "junit.xml")
    if tests is not None:
        cov = coverage_percent(report_dir / "coverage.xml")
        lines += [
            f"**Tests:** {tests}"
            + (f"; line coverage of the benchmark modules {cov}" if cov else ""),
            "",
        ]
    seed = load_json(report_dir / "seed.json")
    if seed is not None:
        ledger = seed["ledger"]
        plan = ledger["plan"]
        nodes = " → ".join(
            f"{n['node']}" + (f" ({n['index']})" if n.get("index") else "")
            for n in plan["nodes"]
        )
        lines += [
            (
                f"**Synthetic data:** {ledger['rows_seeded']:,} events across "
                f"{len(ledger['symbols'])} symbols, loaded with COPY at "
                f"{ledger['copy_rows_per_s']:,} rows/s. Endpoint query plan: "
                f"{nodes}; executed in {plan['execution_ms']} ms; index used: "
                f"{'yes' if plan['ok'] else 'NO'}."
            ),
            "",
        ]
    ab = load_json(report_dir / "agent_ab.json")
    if ab is not None:
        lines += [
            (
                "**Forecast-evidence workflow, base vs this PR (in-process, "
                f"{ab['calls_each']} calls each, synthetic "
                f"{ab['report_rows']}-row report):** "
                f"median {ab['base']['median_ms']} → {ab['head']['median_ms']} ms, "
                f"p99 {ab['base']['p99_ms']} → {ab['head']['p99_ms']} ms "
                f"({ab['speedup_median']}× at the median); identical output: "
                f"{'yes' if ab['identical_output'] else 'NO'}."
            ),
            "",
        ]
    bench = report_dir / "bench.md"
    if bench.exists():
        lines += ["#### Open-loop latency", "", bench.read_text().strip(), ""]
    for name, title in CONTROLS:
        control = report_dir / f"control_{name}.md"
        if control.exists():
            lines += [
                f"#### Control: {title} (not gated)",
                "",
                control.read_text().strip(),
                "",
            ]
    lines += step_windows(load_json(report_dir / "bench.json"))
    pg_stats = report_dir / "pg_stats.txt"
    if pg_stats.exists():
        lines += details(
            "Database vacuum, analyze and checkpoint activity",
            pg_stats.read_text(errors="replace").strip(),
        )
    if failed:
        lines += ["#### Log tails", ""]
        for name in LOGS:
            path = report_dir / name
            if path.exists():
                lines += details(name, tail(path))
    return "\n".join(lines).rstrip() + "\n"


def main() -> int:
    report_dir = Path(sys.argv[1])
    sys.stdout.write(compose(report_dir, dict(os.environ)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
