from __future__ import annotations

import os
import uuid

import pytest


def _require(marker: str, env: str) -> None:
    if os.environ.get(env):
        return
    # CI sets REQUIRE_LOCALSTACK=1, so a missing emulator fails the run
    # instead of silently skipping the tests.
    if os.environ.get("REQUIRE_LOCALSTACK") == "1":
        pytest.fail(f"{marker} test requires {env}, but it is not set")
    pytest.skip(f"{marker} test needs {env}")


@pytest.fixture
def aws():
    _require("localstack", "AWS_ENDPOINT_URL")
    from aws_local import clients

    return clients()


@pytest.fixture
def names():
    suffix = uuid.uuid4().hex[:10]
    return {"bucket": f"it-landing-{suffix}", "stream": f"it-prices-{suffix}"}


@pytest.fixture
def deployed():
    _require("e2e", "LANDING_STREAM")
    from aws_local import clients

    return {
        "clients": clients(),
        "bucket": os.environ["LANDING_BUCKET"],
        "stream": os.environ["LANDING_STREAM"],
        "function": os.environ["LANDING_FUNCTION"],
    }
