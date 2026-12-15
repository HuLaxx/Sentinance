"""Helpers for tests that run against a deployed kind cluster.

Set SENTINANCE_CLUSTER_TESTS=1 to run them. They delete pods, so they refuse
any kubectl context that is not a kind cluster.
"""

import json
import os
import subprocess
import time
from pathlib import Path

import pytest

NAMESPACE = "sentinance"
SCRIPTS = Path(__file__).parent / "incluster"
RESULTS: dict[str, dict] = {}


def pytest_collection_modifyitems(config, items):
    if os.getenv("SENTINANCE_CLUSTER_TESTS") == "1":
        return
    skip = pytest.mark.skip(reason="needs a cluster: SENTINANCE_CLUSTER_TESTS=1")
    for item in items:
        if item.path.name == "test_cluster.py":
            item.add_marker(skip)


def kubectl(*args: str, stdin: str | None = None, timeout: float = 180) -> str:
    done = subprocess.run(
        ["kubectl", "-n", NAMESPACE, *args],
        input=stdin,
        check=False,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if done.returncode != 0:
        raise AssertionError(
            f"kubectl {' '.join(args)} failed:\n{done.stdout[-2000:]}\n{done.stderr[-3000:]}"
        )
    return done.stdout


def get(*args: str) -> dict:
    return json.loads(kubectl("get", *args, "-o", "json"))


def in_pod(script: str, *args: str, pod: str = "toolbox", timeout: float = 180) -> dict:
    """Run a script from incluster/ in a client pod; its last line is JSON."""
    source = (SCRIPTS / script).read_text()
    out = kubectl(
        "exec", "-i", pod, "--", "python", "-", *args, stdin=source, timeout=timeout
    )
    return json.loads(out.strip().splitlines()[-1])


def sql(query: str) -> str:
    return kubectl(
        "exec", "postgres-0", "-c", "postgres", "--",
        "psql", "-U", "sentinance", "-d", "sentinance", "-tAc", query,
    ).strip()  # fmt: skip


def wait_until(check, *, timeout: float, what: str, interval: float = 1.0):
    """Poll until check() is truthy. Transient kubectl failures are retried."""
    deadline = time.monotonic() + timeout
    last: object = None
    while time.monotonic() < deadline:
        try:
            last = check()
            if last:
                return last
        except AssertionError as exc:
            last = str(exc)[-600:]
        time.sleep(interval)
    raise AssertionError(f"timed out after {timeout:.0f}s waiting for {what}: {last}")


@pytest.fixture(scope="session", autouse=True)
def _only_kind(request):
    if os.getenv("SENTINANCE_CLUSTER_TESTS") == "1":
        context = subprocess.run(
            ["kubectl", "config", "current-context"],
            capture_output=True,
            check=True,
            text=True,
        ).stdout.strip()
        assert context.startswith("kind-"), f"refusing to disrupt {context!r}"
    yield
    path = os.getenv("SENTINANCE_CLUSTER_REPORT")
    if path and RESULTS:
        Path(path).write_text(json.dumps(RESULTS, indent=2))
