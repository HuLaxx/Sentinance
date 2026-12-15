"""The rollout gate: pods wait until the database schema suits their image."""

import pytest
from sqlalchemy.exc import OperationalError

import wait_for_schema
from wait_for_schema import packaged_revisions, schema_ready, wait_until_ready


def test_packaged_revisions_come_from_the_shipped_migrations():
    head, known = packaged_revisions()
    assert head in known
    assert len(known) >= 3


@pytest.mark.parametrize(
    ("current", "expected"),
    [
        (None, False),  # empty database, migrations have not run
        ("old", False),  # migrations still behind this image
        ("head", True),
        ("newer", True),  # image rolled back; additive schema is ahead of it
    ],
)
def test_schema_ready_decision(current, expected):
    assert schema_ready(current, head="head", known={"old", "head"}) is expected


@pytest.mark.asyncio
async def test_waits_through_an_unreachable_database_and_a_pending_migration(
    monkeypatch,
):
    answers = iter([OperationalError("select", {}, OSError("refused")), None, "head"])

    async def current_revision():
        answer = next(answers)
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(wait_for_schema, "current_revision", current_revision)
    monkeypatch.setattr(
        wait_for_schema, "packaged_revisions", lambda: ("head", {"head"})
    )
    assert await wait_until_ready(timeout=5, interval=0) == "head"


@pytest.mark.asyncio
async def test_times_out_with_the_revision_it_was_waiting_for(monkeypatch):
    async def current_revision():
        return None

    monkeypatch.setattr(wait_for_schema, "current_revision", current_revision)
    monkeypatch.setattr(
        wait_for_schema, "packaged_revisions", lambda: ("head", {"head"})
    )
    with pytest.raises(TimeoutError, match="head"):
        await wait_until_ready(timeout=0.01, interval=0)
