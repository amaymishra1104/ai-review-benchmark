"""Tests for benchmark SQLite initialization, foreign keys, migrations, and rollback."""

from contextlib import closing
from pathlib import Path
import shutil
import sqlite3

import pytest

from benchmark.db import (
    DEFAULT_MIGRATIONS_DIR,
    connect,
    current_schema_version,
    initialize_database,
    migrate,
    transaction,
)
from benchmark.errors import DatabaseError
from benchmark.repository import BenchmarkRepository


def test_initialize_database_creates_expected_tables_and_enforces_foreign_keys(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "bench.sqlite"
    with closing(initialize_database(db_path)) as conn:
        assert current_schema_version(conn) == 3
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 3
        assert conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1

        tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            ).fetchall()
        }
        assert {
            "schema_migrations",
            "runs",
            "providers",
            "cases",
            "attempts",
            "review_artifacts",
            "findings",
            "grades",
            "provider_repos",
            "provisioned_prs",
            "pr_equivalence_records",
            "collection_checkpoints",
            "observed_events",
            "review_observations",
        }.issubset(tables)

        # Direct SQLite insert violating foreign keys must fail.
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                """
                INSERT INTO attempts (
                    attempt_id, run_id, provider_id, case_id, status,
                    attempt_number, input_fingerprint, created_at
                ) VALUES ('att_bad', 'no_run', 'no_prov', 'no_case', 'pending', 1, 'fp', '2026-01-01T00:00:00Z')
                """
            )


def test_foreign_key_restrict_prevents_deleting_referenced_parent(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "restrict.sqlite"
    with closing(initialize_database(db_path)) as conn:
        repo = BenchmarkRepository(conn)
        run = repo.create_run(config={"batch": "pilot"})
        repo.register_provider(provider_id="prov-a", name="Provider A")
        repo.register_case(case_id="01", title="Case 01")
        repo.create_attempt(run_id=run.run_id, provider_id="prov-a", case_id="01")

        with pytest.raises(sqlite3.IntegrityError):
            conn.execute("DELETE FROM runs WHERE run_id = ?", (run.run_id,))


def test_migrate_orders_numerically_and_rolls_back_failed_migration(
    tmp_path: Path,
) -> None:
    mig_dir = tmp_path / "migrations"
    mig_dir.mkdir()
    shutil.copyfile(DEFAULT_MIGRATIONS_DIR / "001_initial.sql", mig_dir / "001_initial.sql")
    (mig_dir / "2_add_notes_table.sql").write_text(
        "CREATE TABLE notes (id INTEGER PRIMARY KEY);\n",
        encoding="utf-8",
    )
    (mig_dir / "10_alter_notes_table.sql").write_text(
        "ALTER TABLE notes ADD COLUMN body TEXT;\n",
        encoding="utf-8",
    )

    with closing(connect(tmp_path / "ordered.sqlite")) as conn:
        version = migrate(conn, migrations_dir=mig_dir)
        assert version == 10
        cols = {row[1] for row in conn.execute("PRAGMA table_info(notes)").fetchall()}
        assert cols == {"id", "body"}

        # Adding a broken migration must roll back partial DDL and keep version at 10.
        (mig_dir / "11_broken.sql").write_text(
            "CREATE TABLE temp_partial (id INTEGER PRIMARY KEY);\nNOT VALID SQL;\n",
            encoding="utf-8",
        )
        with pytest.raises(DatabaseError):
            migrate(conn, migrations_dir=mig_dir)

        assert current_schema_version(conn) == 10
        assert (
            conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'temp_partial'"
            ).fetchone()
            is None
        )


def test_transaction_rolls_back_on_exception_and_supports_nested_savepoints(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "tx.sqlite"
    with closing(initialize_database(db_path)) as conn:
        repo = BenchmarkRepository(conn)
        repo.register_provider(provider_id="prov-1", name="Provider One")

        with pytest.raises(RuntimeError, match="abort"):
            with transaction(conn):
                conn.execute(
                    """
                    INSERT INTO providers (provider_id, name, config_json, enabled, created_at, updated_at)
                    VALUES ('prov-2', 'Provider Two', '{}', 1, '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z')
                    """
                )
                raise RuntimeError("abort")

        providers = [p.provider_id for p in repo.list_providers()]
        assert providers == ["prov-1"]

        # Nested savepoint rollback preserves outer transaction work.
        with transaction(conn):
            conn.execute(
                """
                INSERT INTO providers (provider_id, name, config_json, enabled, created_at, updated_at)
                VALUES ('prov-outer', 'Outer', '{}', 1, '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z')
                """
            )
            with pytest.raises(RuntimeError, match="inner-abort"):
                with transaction(conn):
                    conn.execute(
                        """
                        INSERT INTO providers (provider_id, name, config_json, enabled, created_at, updated_at)
                        VALUES ('prov-inner', 'Inner', '{}', 1, '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z')
                        """
                    )
                    raise RuntimeError("inner-abort")

        assert [p.provider_id for p in repo.list_providers()] == ["prov-1", "prov-outer"]


def test_transaction_rolls_back_on_keyboard_interrupt_without_masking(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "interrupt.sqlite"
    with closing(initialize_database(db_path)) as conn:
        repo = BenchmarkRepository(conn)
        repo.register_provider(provider_id="prov-1", name="Provider One")

        with pytest.raises(KeyboardInterrupt):
            with transaction(conn):
                conn.execute(
                    """
                    INSERT INTO providers (provider_id, name, config_json, enabled, created_at, updated_at)
                    VALUES ('prov-int', 'Interrupted', '{}', 1, '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z')
                    """
                )
                raise KeyboardInterrupt()

        assert conn.in_transaction is False
        assert [p.provider_id for p in repo.list_providers()] == ["prov-1"]


def test_migrate_rejects_duplicate_versions_and_missing_numeric_prefix(
    tmp_path: Path,
) -> None:
    dup_dir = tmp_path / "dup_migrations"
    dup_dir.mkdir()
    shutil.copyfile(DEFAULT_MIGRATIONS_DIR / "001_initial.sql", dup_dir / "001_initial.sql")
    (dup_dir / "1_duplicate.sql").write_text("SELECT 1;\n", encoding="utf-8")

    with closing(connect(tmp_path / "dup.sqlite")) as conn:
        with pytest.raises(DatabaseError, match="Duplicate migration version"):
            migrate(conn, migrations_dir=dup_dir)

    bad_dir = tmp_path / "bad_migrations"
    bad_dir.mkdir()
    (bad_dir / "initial.sql").write_text("SELECT 1;\n", encoding="utf-8")

    with closing(connect(tmp_path / "bad.sqlite")) as conn:
        with pytest.raises(DatabaseError, match="<number>_"):
            migrate(conn, migrations_dir=bad_dir)


def test_operations_on_unmigrated_database_fail_safely(tmp_path: Path) -> None:
    with closing(connect(tmp_path / "unmigrated.sqlite")) as conn:
        assert current_schema_version(conn) == 0
        repo = BenchmarkRepository(conn)
        with pytest.raises(DatabaseError, match="not migrated"):
            repo.create_run(config={"batch": "pilot"})


def test_provider_repos_rejects_public_repository_in_sqlite_check(tmp_path: Path) -> None:
    with closing(initialize_database(tmp_path / "private_check.sqlite")) as conn:
        repo = BenchmarkRepository(conn)
        run = repo.create_run(config={"batch": "priv"})
        repo.register_provider(provider_id="p1", name="P1", config={"app_slug": "app1"})
        repo.register_case(case_id="01", title="Case 1")
        att = repo.create_attempt(run_id=run.run_id, provider_id="p1", case_id="01")
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                """
                INSERT INTO provider_repos (
                    repo_id, attempt_id, run_id, provider_id, case_id, context_mode,
                    owner, repo_name, full_name, base_branch, base_commit, is_private,
                    lifecycle_state, created_at, updated_at, metadata_json
                ) VALUES (
                    'repo_bad', ?, ?, 'p1', '01', 'code_only',
                    'owner', 'name', 'owner/name', 'main', 'abc', 0,
                    'created', '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z', '{}'
                )
                """,
                (att.attempt_id, run.run_id),
            )
