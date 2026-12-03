"""SQLite connection management, transaction boundaries, and numeric migrations."""

from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
import sqlite3
import uuid

from benchmark.errors import BenchmarkError, DatabaseError


DEFAULT_MIGRATIONS_DIR = Path(__file__).with_name("migrations")


def utc_now_iso() -> str:
    """Return the current UTC timestamp as an ISO-8601 string with Z suffix."""
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def connect(db_path: Path | str, *, busy_timeout_ms: int = 5000) -> sqlite3.Connection:
    """Open a configured SQLite connection with foreign keys and explicit transactions."""
    target = str(db_path)
    try:
        conn = sqlite3.connect(
            target,
            isolation_level=None,
            timeout=busy_timeout_ms / 1000.0,
        )
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute(f"PRAGMA busy_timeout = {int(busy_timeout_ms)}")
        if target != ":memory:" and not target.startswith("file::memory:"):
            conn.execute("PRAGMA journal_mode = WAL")
            conn.execute("PRAGMA synchronous = NORMAL")
        return conn
    except sqlite3.Error as error:
        raise DatabaseError(f"Failed to open SQLite database {target!r}: {error}") from error


@contextmanager
def transaction(conn: sqlite3.Connection) -> Iterator[sqlite3.Connection]:
    """Run operations inside an atomic BEGIN IMMEDIATE or SAVEPOINT transaction."""
    nested = conn.in_transaction
    savepoint = f"sp_{uuid.uuid4().hex}"
    try:
        if nested:
            conn.execute(f"SAVEPOINT {savepoint}")
        else:
            conn.execute("BEGIN IMMEDIATE")
    except sqlite3.Error as error:
        raise DatabaseError(f"Failed to start SQLite transaction: {error}") from error

    try:
        yield conn
    except BaseException as exc:
        try:
            if nested:
                conn.execute(f"ROLLBACK TO SAVEPOINT {savepoint}")
                conn.execute(f"RELEASE SAVEPOINT {savepoint}")
            elif conn.in_transaction:
                conn.execute("ROLLBACK")
        except sqlite3.Error:
            pass
        if isinstance(exc, BenchmarkError):
            raise
        if isinstance(exc, sqlite3.Error):
            raise DatabaseError(f"SQLite operation failed and was rolled back: {exc}") from exc
        raise

    try:
        if nested:
            conn.execute(f"RELEASE SAVEPOINT {savepoint}")
        else:
            conn.execute("COMMIT")
    except sqlite3.Error as error:
        try:
            if not nested and conn.in_transaction:
                conn.execute("ROLLBACK")
        except sqlite3.Error:
            pass
        raise DatabaseError(f"Failed to commit SQLite transaction: {error}") from error


def _split_sql_statements(sql_text: str) -> list[str]:
    statements: list[str] = []
    buffer: list[str] = []
    for line in sql_text.splitlines(keepends=True):
        buffer.append(line)
        candidate = "".join(buffer)
        if sqlite3.complete_statement(candidate):
            stripped = candidate.strip()
            if stripped:
                statements.append(stripped)
            buffer.clear()
    remainder = "".join(buffer).strip()
    if remainder:
        statements.append(remainder)
    return statements


def _migration_number(path: Path) -> int:
    prefix, sep, _ = path.name.partition("_")
    if not sep or not prefix.isdigit():
        raise DatabaseError(
            f"Migration filename {path.name!r} must start with '<number>_'."
        )
    return int(prefix)


def current_schema_version(conn: sqlite3.Connection) -> int:
    """Return the highest applied benchmark migration version, or 0 if uninitialized."""
    try:
        has_table = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'schema_migrations'"
        ).fetchone()
        if not has_table:
            return 0
        row = conn.execute("SELECT COALESCE(MAX(version), 0) FROM schema_migrations").fetchone()
        return int(row[0]) if row else 0
    except sqlite3.Error as error:
        raise DatabaseError(f"Failed to read schema version: {error}") from error


def migrate(
    conn: sqlite3.Connection,
    migrations_dir: Path | None = None,
) -> int:
    """Apply pending numbered SQL migrations in strict numeric order."""
    directory = migrations_dir or DEFAULT_MIGRATIONS_DIR
    if not directory.is_dir():
        raise DatabaseError(f"Migrations directory does not exist: {directory}")

    paths = sorted(directory.glob("*.sql"), key=_migration_number)
    seen_versions: set[int] = set()
    ordered: list[tuple[int, Path]] = []
    for path in paths:
        number = _migration_number(path)
        if number in seen_versions:
            raise DatabaseError(f"Duplicate migration version {number} in {directory}.")
        seen_versions.add(number)
        ordered.append((number, path))

    version = current_schema_version(conn)
    for number, path in ordered:
        if number <= version:
            continue
        sql_text = path.read_text(encoding="utf-8")
        statements = _split_sql_statements(sql_text)
        with transaction(conn):
            for statement in statements:
                conn.execute(statement)
            conn.execute(
                "INSERT INTO schema_migrations (version, name, applied_at) VALUES (?, ?, ?)",
                (number, path.name, utc_now_iso()),
            )
            conn.execute(f"PRAGMA user_version = {number}")
        version = number
    return version


def initialize_database(db_path: Path | str) -> sqlite3.Connection:
    """Open a benchmark database connection and apply all pending migrations."""
    conn = connect(db_path)
    try:
        migrate(conn)
    except Exception:
        conn.close()
        raise
    return conn
