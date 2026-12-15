"""Hold a pod back until the database schema suits the code in its image.

Runs as an init container. A rolling update then cannot send traffic to a
version whose migrations have not been applied, and a rollback to an older
image is still allowed when the database is already ahead of it.
"""

import asyncio
import os
import sys
import time
from pathlib import Path

from alembic.config import Config
from alembic.script import ScriptDirectory
from sqlalchemy import text
from sqlalchemy.exc import ProgrammingError, SQLAlchemyError

from database import engine

APP_DIR = Path(__file__).parent


def packaged_revisions() -> tuple[str, set[str]]:
    """Return the head revision and every revision shipped with this image."""
    config = Config()
    config.set_main_option("script_location", str(APP_DIR / "migrations"))
    scripts = ScriptDirectory.from_config(config)
    head = scripts.get_current_head()
    if head is None:
        raise RuntimeError("No Alembic migrations are packaged with this image")
    return head, {script.revision for script in scripts.walk_revisions()}


def schema_ready(current: str | None, *, head: str, known: set[str]) -> bool:
    """True at this image's head, or at a revision newer than the image knows."""
    if current is None:
        return False
    return current == head or current not in known


async def current_revision() -> str | None:
    """Read the applied revision; None when migrations have never run."""
    async with engine.connect() as connection:
        try:
            return await connection.scalar(
                text("SELECT version_num FROM alembic_version")
            )
        except ProgrammingError:
            return None


async def wait_until_ready(*, timeout: float, interval: float = 1.0) -> str:
    head, known = packaged_revisions()
    deadline = time.monotonic() + timeout
    reported = None
    while True:
        try:
            current = await current_revision()
            state = f"database is at {current!r}"
        except (OSError, SQLAlchemyError) as exc:
            current = None
            # The type only: driver messages can repeat connection details.
            state = f"database unavailable ({type(exc).__name__})"
        if current is not None and schema_ready(current, head=head, known=known):
            return current
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Schema {head!r} not ready: {state}")
        if state != reported:
            print(f"waiting for schema {head}: {state}", flush=True)
            reported = state
        await asyncio.sleep(interval)


async def main() -> None:
    timeout = float(os.getenv("SCHEMA_WAIT_TIMEOUT_SECONDS", "300"))
    try:
        revision = await wait_until_ready(timeout=timeout)
    finally:
        await engine.dispose()
    print(f"schema ready at {revision}", flush=True)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except TimeoutError as exc:
        sys.exit(str(exc))
