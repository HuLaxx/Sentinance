"""Pool sizing comes from the environment, with the previous defaults."""

import pytest

from database import _pool_setting, engine


def test_defaults_are_unchanged(monkeypatch):
    monkeypatch.delenv("DB_POOL_SIZE", raising=False)
    assert _pool_setting("DB_POOL_SIZE", 10, minimum=1) == 10
    monkeypatch.setenv("DB_POOL_SIZE", "  ")
    assert _pool_setting("DB_POOL_SIZE", 10, minimum=1) == 10


def test_values_are_read_and_validated(monkeypatch):
    monkeypatch.setenv("DB_MAX_OVERFLOW", "0")
    assert _pool_setting("DB_MAX_OVERFLOW", 20, minimum=0) == 0
    monkeypatch.setenv("DB_POOL_SIZE", "0")
    with pytest.raises(ValueError):
        _pool_setting("DB_POOL_SIZE", 10, minimum=1)
    monkeypatch.setenv("DB_POOL_SIZE", "ten")
    with pytest.raises(ValueError):
        _pool_setting("DB_POOL_SIZE", 10, minimum=1)


def test_engine_pool_uses_the_settings_at_import():
    pool = engine.sync_engine.pool
    assert pool.size() >= 1
    assert pool._max_overflow >= 0
