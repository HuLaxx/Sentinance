"""Turn the smoke run's report directory into a pull request comment."""

import json
import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path


def junit(path: Path) -> list[str]:
    root = ET.parse(path).getroot()
    suites = root.findall("testsuite") if root.tag == "testsuites" else [root]
    count = {
        key: sum(int(suite.get(key, 0)) for suite in suites)
        for key in ("tests", "failures", "errors", "skipped")
    }
    bad = count["failures"] + count["errors"]
    passed = count["tests"] - bad - count["skipped"]
    lines = [
        f"**{path.stem}:** {passed} passed, {bad} failed, {count['skipped']} skipped"
    ]
    for case in root.iter("testcase"):
        for tag in ("failure", "error"):
            problem = case.find(tag)
            if problem is not None:
                message = (problem.get("message") or "")[:500].replace("\n", " ")
                lines.append(f"- ❌ `{case.get('name')}`: {message}")
    return lines


def measurements(data: dict) -> list[str]:
    rows: list[tuple[str, str]] = []
    if r := data.get("golden_path"):
        rows.append(
            ("Kafka → ledger → API, one event", f"{r['seen_in_api_seconds']} s")
        )
    if r := data.get("consumer_kill"):
        rows.append(
            (
                "Consumer killed mid-stream",
                f"{r['published']:,} published ({r['repeated_ids']} repeated IDs), "
                f"killed at {r['rows_when_killed']:,} rows, {r['rows_final']:,} stored, "
                f"{r['missing']} missing, {r['duplicates']} duplicates, "
                f"{r['seconds_publish_to_last_row']} s to the last row",
            )
        )
    if r := data.get("postgres_restart"):
        rows.append(
            (
                "PostgreSQL stopped and restarted",
                f"{r['rows_before']:,} rows kept, {r['published_during_outage']} "
                f"published while down all stored in {r['backlog_stored_seconds']} s, "
                f"API ready again in {r['api_ready_again_seconds']} s",
            )
        )
    for key, label in (
        ("websocket", "WebSocket fan-out"),
        ("websocket_after_redis_restart", "WebSocket fan-out after Redis was killed"),
    ):
        if r := data.get(key):
            result = f"{r['delivered_to']}/{r['api_pods']} API pods"
            if key == "websocket_after_redis_restart":
                result += f", listeners back {r['listeners_ready_seconds']} s after"
            rows.append((label, result))
    if r := data.get("rolling_update"):
        rows.append(
            (
                "Rolling update under load",
                f"{r['requests']:,} requests at {r['rps']}/s, **{r['failed']} failed**, "
                f"p50/p95/p99 {r['p50_ms']}/{r['p95_ms']}/{r['p99_ms']} ms, "
                f"rollout {r['rollout_seconds']} s",
            )
        )
    if r := data.get("autoscaling_idle"):
        rows.append(
            (
                "HPA at idle",
                ", ".join(
                    f"{name}: {v['cpu_percent']}% CPU, {v['replicas']} replicas"
                    for name, v in sorted(r.items())
                ),
            )
        )
    if r := data.get("memory"):
        rows.append(
            ("Pod memory", ", ".join(f"{pod} {mem}" for pod, mem in sorted(r.items())))
        )
    if not rows:
        return []
    return ["", "| Measured | Result |", "| --- | --- |"] + [
        f"| {label} | {value} |" for label, value in rows
    ]


def tail(path: Path, lines: int) -> list[str]:
    text = path.read_text(errors="replace").splitlines()[-lines:]
    return [
        "",
        f"<details><summary>Tail of {path.name}</summary>",
        "",
        "```",
        *text,
        "```",
        "</details>",
    ]


def main() -> None:
    report = Path(sys.argv[1])
    outcomes = {
        key.removeprefix("OUTCOME_").lower(): value or "skipped"
        for key, value in os.environ.items()
        if key.startswith("OUTCOME_")
    }
    ok = bool(outcomes) and all(value == "success" for value in outcomes.values())
    sha = os.environ.get("HEAD_SHA", "")[:7]
    out = [
        f"### {'✅' if ok else '❌'} Kubernetes on kind: `{sha}`",
        " · ".join(f"{key}: **{value}**" for key, value in outcomes.items())
        + f" · [run]({os.environ.get('RUN_URL', '')})",
        "",
    ]
    for path in sorted(report.glob("*.xml")):
        out += junit(path)
    results = report / "cluster.json"
    if results.exists():
        out += measurements(json.loads(results.read_text()))
        out += [
            "",
            "_Single-node kind cluster on a GitHub-hosted runner, synthetic events. "
            "Load generator, API and databases share one machine, so these are not "
            "production figures._",
        ]
    for step, name in (
        ("manifests", "manifests.log"),
        ("build", "build.log"),
        ("deploy", "deploy.log"),
        ("cluster", "cluster.log"),
        ("redeploy", "deploy.log"),
    ):
        if outcomes.get(step) == "failure" and (report / name).exists():
            out += tail(report / name, 150)
    if not ok and (report / "state.log").exists():
        out += tail(report / "state.log", 100)
    print("\n".join(out)[:65000])


if __name__ == "__main__":
    main()
