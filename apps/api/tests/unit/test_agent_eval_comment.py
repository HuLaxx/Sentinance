"""PR comment for the agent evaluation: outcomes, numbers, and log tails on failure."""

from pathlib import Path

from evals.agent_eval_comment import MARKER, build_comment, main

JUNIT = """<?xml version="1.0"?>
<testsuites><testsuite tests="10" failures="1" errors="0" skipped="2"/></testsuites>
"""
COVERAGE = '<?xml version="1.0"?><coverage line-rate="0.9312"></coverage>'


def write(report_dir: Path, name: str, text: str) -> None:
    (report_dir / name).write_text(text, encoding="utf-8")


def test_success_comment_has_numbers_and_no_log_tails(tmp_path: Path):
    write(tmp_path, "junit.xml", JUNIT)
    write(tmp_path, "coverage.xml", COVERAGE)
    write(tmp_path, "report.md", "| Metric | Result |\n| --- | --- |\n| x | 1 |\n")
    write(tmp_path, "tests.log", "secret-free log line\n")
    comment = build_comment(
        tmp_path,
        {
            "OUTCOME_TESTS": "success",
            "OUTCOME_EVAL_GATE": "success",
            "HEAD_SHA": "abcdef1234",
            "RUN_URL": "https://example.invalid/run",
        },
    )
    assert comment.startswith(MARKER)
    assert "Market agent evaluation: passed" in comment
    assert "7 passed, 1 failed, 0 errors, 2 skipped" in comment
    assert "93.1% line coverage" in comment
    assert "| x | 1 |" in comment
    assert "`abcdef1`" in comment
    assert "<details" not in comment


def test_failure_comment_includes_the_failed_step_log_tail(tmp_path: Path):
    lines = [f"line {i}" for i in range(200)] + ["AssertionError: boom ```"]
    write(tmp_path, "eval.log", "\n".join(lines))
    write(
        tmp_path,
        "report.json",
        '{"gate": {"failures": ["planner.f1 = 0.5 (required >= 0.9)"]}}',
    )
    comment = build_comment(
        tmp_path, {"OUTCOME_1_TESTS": "success", "OUTCOME_3_EVAL_GATE": "failure"}
    )
    assert "Market agent evaluation: failed" in comment
    assert "| eval gate | failure |" in comment
    assert "planner.f1 = 0.5" in comment
    assert "AssertionError: boom '''" in comment
    assert "line 199" in comment and "line 100" not in comment


def test_missing_artifacts_are_reported_not_raised(tmp_path: Path):
    comment = build_comment(tmp_path, {"OUTCOME_TESTS": "failure"})
    assert "(no log written)" in comment


def test_cli_requires_one_argument(capsys):
    assert main([]) == 2
    assert "Usage" in capsys.readouterr().err
