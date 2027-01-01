"""Build the pull-request comment for the drift-monitoring and model-registry workflow.

Usage: python -m evals.drift_eval_comment REPORT_DIR > comment.md

Reads what the workflow left in REPORT_DIR (junit.xml, coverage.xml,
report.json, report.md and *.log) and the step outcomes from OUTCOME_*
environment variables. When a step did not succeed, the tail of its log is
included, because Actions logs are not readable from where the PR is reviewed.
"""

from __future__ import annotations

import json
import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

MARKER = "<!-- sentinance-drift-registry-eval -->"
LOG_TAIL_LINES = 60
STEP_LOGS = {
    "TESTS": "tests.log",
    "EVAL_GATE": "eval.log",
    "REPEAT": "repeat.log",
}


def junit_summary(path: Path) -> str | None:
    if not path.exists():
        return None
    root = ET.parse(path).getroot()
    suites = [root] if root.tag == "testsuite" else list(root.iter("testsuite"))
    totals = {"tests": 0, "failures": 0, "errors": 0, "skipped": 0}
    for suite in suites:
        for key in totals:
            totals[key] += int(suite.get(key, 0))
    passed = totals["tests"] - totals["failures"] - totals["errors"] - totals["skipped"]
    return (
        f"{passed} passed, {totals['failures']} failed, {totals['errors']} errors, "
        f"{totals['skipped']} skipped"
    )


def coverage_summary(path: Path) -> str | None:
    if not path.exists():
        return None
    rate = ET.parse(path).getroot().get("line-rate")
    return f"{float(rate) * 100:.1f}% line coverage" if rate is not None else None


def tail(path: Path, lines: int = LOG_TAIL_LINES) -> str:
    if not path.exists():
        return "(no log written)"
    content = path.read_text(encoding="utf-8", errors="replace").splitlines()
    return "\n".join(content[-lines:]).replace("```", "'''")


def outcomes(environ: dict[str, str]) -> list[tuple[str, str]]:
    return sorted(
        (key.removeprefix("OUTCOME_"), value or "skipped")
        for key, value in environ.items()
        if key.startswith("OUTCOME_")
    )


def build_comment(report_dir: Path, environ: dict[str, str]) -> str:
    steps = outcomes(environ)
    failed = [name for name, outcome in steps if outcome not in {"success", "skipped"}]
    status = "failed" if failed else "passed"
    lines = [
        MARKER,
        f"## Drift monitoring and model registry evaluation: {status}",
        "",
        (
            "Pinned real hourly BTCUSDT sample. Drift windows are SEMI-SYNTHETIC "
            "(block-bootstrapped real bars with injected shifts); serving faults are "
            "SEMI-SYNTHETIC (injected into the real holdout replay); forecast errors, "
            "gate statistics and the real-data drift findings are from unmodified bars."
        ),
        "",
    ]
    sha, run_url = environ.get("HEAD_SHA", "")[:7], environ.get("RUN_URL", "")
    if sha or run_url:
        lines += [f"Commit `{sha}` · [workflow run]({run_url})", ""]
    lines += ["| Step | Outcome |", "| --- | --- |"]
    lines += [
        f"| {name.lstrip('0123456789_').lower().replace('_', ' ')} | {outcome} |"
        for name, outcome in steps
    ]
    facts = [
        fact
        for fact in (
            junit_summary(report_dir / "junit.xml"),
            coverage_summary(report_dir / "coverage.xml"),
        )
        if fact
    ]
    if facts:
        lines += ["", "**Tests:** " + "; ".join(facts)]
    report_md = report_dir / "report.md"
    if report_md.exists():
        lines += ["", report_md.read_text(encoding="utf-8").rstrip()]
    report_json = report_dir / "report.json"
    if report_json.exists():
        gate = json.loads(report_json.read_text()).get("gate", {})
        if gate.get("failures"):
            lines += ["", "**Gate failures:**"]
            lines += [f"- {failure}" for failure in gate["failures"]]
    for name in failed:
        # Outcomes are numbered for ordering: OUTCOME_2_EVAL_GATE -> EVAL_GATE.
        log_name = STEP_LOGS.get(name.lstrip("0123456789_"))
        if log_name:
            lines += [
                "",
                f"<details open><summary>{log_name}: last lines</summary>",
                "",
                "```text",
                tail(report_dir / log_name),
                "```",
                "</details>",
            ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        print(__doc__, file=sys.stderr)
        return 2
    sys.stdout.write(build_comment(Path(args[0]), dict(os.environ)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
