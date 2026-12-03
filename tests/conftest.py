"""Shared pytest fixtures for the report service test suite."""

from collections.abc import Iterator
from contextlib import closing
from pathlib import Path
import sqlite3

import pytest

import reports


@pytest.fixture
def unmigrated_db(tmp_path: Path) -> Iterator[sqlite3.Connection]:
    """Yield an open temporary SQLite connection with no migrations applied."""
    db_path = tmp_path / "reports.sqlite"
    with closing(sqlite3.connect(db_path)) as conn:
        yield conn


@pytest.fixture
def db(unmigrated_db: sqlite3.Connection) -> sqlite3.Connection:
    """Yield a temporary SQLite connection migrated to the latest baseline schema."""
    reports.migrate(unmigrated_db)
    return unmigrated_db
