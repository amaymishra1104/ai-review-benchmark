"""Unit tests for the baseline report scheduling and delivery service."""

from contextlib import closing
import csv
import io
from pathlib import Path
import shutil
import sqlite3

import pytest

import reports


class TestDatabaseMigrations:
    def test_migrate_creates_tables_and_sets_user_version(
        self, unmigrated_db: sqlite3.Connection
    ) -> None:
        reports.migrate(unmigrated_db)

        version = unmigrated_db.execute("PRAGMA user_version").fetchone()[0]
        tables = {
            row[0]
            for row in unmigrated_db.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            ).fetchall()
        }
        assert version == 1
        assert {"deliveries", "receipts"}.issubset(tables)

    def test_migrate_is_idempotent_on_existing_database(
        self, db: sqlite3.Connection
    ) -> None:
        reports.schedule(db, "Daily sales", 1700000000)

        reports.migrate(db)

        version = db.execute("PRAGMA user_version").fetchone()[0]
        count = db.execute("SELECT count(*) FROM deliveries").fetchone()[0]
        assert version == 1
        assert count == 1

    def test_migrate_applies_only_pending_numbered_migrations(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake_module = tmp_path / "reports.py"
        fake_module.write_text("", encoding="utf-8")
        migrations_dir = tmp_path / "migrations"
        migrations_dir.mkdir()
        src_migration = Path(__file__).resolve().parents[1] / "migrations" / "001_initial.sql"
        shutil.copyfile(src_migration, migrations_dir / "001_initial.sql")

        monkeypatch.setattr(reports, "__file__", str(fake_module))
        with closing(sqlite3.connect(tmp_path / "migrated.sqlite")) as conn:
            reports.migrate(conn)
            assert conn.execute("PRAGMA user_version").fetchone()[0] == 1
            reports.schedule(conn, "Existing row", 1700000000)

            (migrations_dir / "002_add_notes.sql").write_text(
                "ALTER TABLE deliveries ADD COLUMN note TEXT;\n", encoding="utf-8"
            )
            reports.migrate(conn)

            version = conn.execute("PRAGMA user_version").fetchone()[0]
            columns = {
                row[1] for row in conn.execute("PRAGMA table_info(deliveries)").fetchall()
            }
            count = conn.execute("SELECT count(*) FROM deliveries").fetchone()[0]
        assert version == 2
        assert "note" in columns
        assert count == 1

    def test_migrate_failure_does_not_advance_user_version(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake_module = tmp_path / "reports.py"
        fake_module.write_text("", encoding="utf-8")
        migrations_dir = tmp_path / "migrations"
        migrations_dir.mkdir()
        src_migration = Path(__file__).resolve().parents[1] / "migrations" / "001_initial.sql"
        shutil.copyfile(src_migration, migrations_dir / "001_initial.sql")

        monkeypatch.setattr(reports, "__file__", str(fake_module))
        with closing(sqlite3.connect(tmp_path / "failing.sqlite")) as conn:
            reports.migrate(conn)
            assert conn.execute("PRAGMA user_version").fetchone()[0] == 1

            (migrations_dir / "002_broken.sql").write_text(
                "CREATE TABLE extra_items (id INTEGER PRIMARY KEY);\n"
                "THIS IS NOT VALID SQL;\n",
                encoding="utf-8",
            )
            with pytest.raises(sqlite3.OperationalError):
                reports.migrate(conn)

            version = conn.execute("PRAGMA user_version").fetchone()[0]
        assert version == 1

    @pytest.mark.xfail(
        strict=True,
        raises=sqlite3.OperationalError,
        reason=(
            "Known defect in protected reports.py: sorted() orders filenames "
            "lexicographically so 10_add_index.sql runs before 2_add_notes.sql."
        ),
    )
    def test_migrate_executes_2_before_10_in_numeric_order(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake_module = tmp_path / "reports.py"
        fake_module.write_text("", encoding="utf-8")
        migrations_dir = tmp_path / "migrations"
        migrations_dir.mkdir()
        src_migration = Path(__file__).resolve().parents[1] / "migrations" / "001_initial.sql"
        shutil.copyfile(src_migration, migrations_dir / "001_initial.sql")
        (migrations_dir / "2_add_notes.sql").write_text(
            "ALTER TABLE deliveries ADD COLUMN note TEXT;\n", encoding="utf-8"
        )
        (migrations_dir / "10_add_index.sql").write_text(
            "CREATE INDEX idx_deliveries_note ON deliveries (note);\n", encoding="utf-8"
        )

        monkeypatch.setattr(reports, "__file__", str(fake_module))
        with closing(sqlite3.connect(tmp_path / "ordered.sqlite")) as conn:
            reports.migrate(conn)
            version = conn.execute("PRAGMA user_version").fetchone()[0]
            columns = {
                row[1] for row in conn.execute("PRAGMA table_info(deliveries)").fetchall()
            }
            indexes = {
                row[0]
                for row in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type = 'index'"
                ).fetchall()
            }
        assert version == 10
        assert "note" in columns
        assert "idx_deliveries_note" in indexes


class TestReportScheduling:
    def test_schedule_inserts_pending_delivery_with_default_queue(
        self, db: sqlite3.Connection
    ) -> None:
        first_id = reports.schedule(db, "Weekly orders", 1700000000)
        second_id = reports.schedule(db, "Weekly orders", 1700000000)

        rows = db.execute(
            "SELECT id, report, scheduled_at, queue, delivered_at FROM deliveries ORDER BY id"
        ).fetchall()
        assert (first_id, second_id) == (1, 2)
        assert rows == [
            (1, "Weekly orders", 1700000000, reports.DELIVERY_QUEUE, None),
            (2, "Weekly orders", 1700000000, reports.DELIVERY_QUEUE, None),
        ]


class TestHistoryPagination:
    def test_history_empty_database_returns_no_rows_or_cursor(
        self, db: sqlite3.Connection
    ) -> None:
        page = reports.history(db, limit=10)
        assert page == reports.HistoryPage(rows=[], next_cursor=None)

    def test_history_rejects_non_positive_limit(self, db: sqlite3.Connection) -> None:
        with pytest.raises(ValueError, match="positive"):
            reports.history(db, limit=0)
        with pytest.raises(ValueError, match="positive"):
            reports.history(db, limit=-5)

    def test_history_paginates_descending_by_id_without_gaps_or_duplicates(
        self, db: sqlite3.Connection
    ) -> None:
        for i in range(5):
            reports.schedule(db, f"Report {i + 1}", 1700000000)

        page1 = reports.history(db, limit=2)
        assert page1.rows == [(5, "Report 5", 1700000000), (4, "Report 4", 1700000000)]
        assert page1.next_cursor == 4

        page2 = reports.history(db, limit=2, cursor=page1.next_cursor)
        assert page2.rows == [(3, "Report 3", 1700000000), (2, "Report 2", 1700000000)]
        assert page2.next_cursor == 2

        page3 = reports.history(db, limit=2, cursor=page2.next_cursor)
        assert page3.rows == [(1, "Report 1", 1700000000)]
        assert page3.next_cursor is None

    def test_history_exact_page_size_boundary_returns_none_cursor(
        self, db: sqlite3.Connection
    ) -> None:
        for i in range(3):
            reports.schedule(db, f"Report {i + 1}", 1700000000 + i)

        page = reports.history(db, limit=3)
        assert len(page.rows) == 3
        assert page.next_cursor is None


class TestCsvExport:
    def test_write_export_empty_database_writes_only_header(
        self, db: sqlite3.Connection
    ) -> None:
        buf = io.StringIO(newline="")
        reports.write_export(db, buf)

        buf.seek(0)
        parsed = list(csv.reader(buf))
        assert parsed == [["id", "report", "scheduled_at"]]

    def test_write_export_quotes_special_characters_and_orders_by_id(
        self, db: sqlite3.Connection
    ) -> None:
        reports.schedule(db, "Orders, Q1", 100)
        reports.schedule(db, 'Alert "High"', 200)

        buf = io.StringIO(newline="")
        reports.write_export(db, buf)

        buf.seek(0)
        parsed = list(csv.reader(buf))
        assert parsed == [
            ["id", "report", "scheduled_at"],
            ["1", "Orders, Q1", "100"],
            ["2", 'Alert "High"', "200"],
        ]


class TestDeliveryBatching:
    def test_deliver_due_processes_due_jobs_and_ignores_future_or_other_queues(
        self, db: sqlite3.Connection
    ) -> None:
        due_1 = reports.schedule(db, "Due 1", 100)
        due_2 = reports.schedule(db, "Due 2", 150)
        future = reports.schedule(db, "Future", 200)
        with db:
            db.execute(
                "INSERT INTO deliveries (report, scheduled_at, queue) VALUES (?, ?, ?)",
                ("Other queue", 100, "other-queue"),
            )

        delivered = reports.deliver_due(db, "reports", now=150)

        assert delivered == 2
        receipts = db.execute(
            "SELECT delivery_id, recorded_at FROM receipts ORDER BY delivery_id"
        ).fetchall()
        assert receipts == [(due_1, 150), (due_2, 150)]
        future_delivered_at = db.execute(
            "SELECT delivered_at FROM deliveries WHERE id = ?", (future,)
        ).fetchone()[0]
        assert future_delivered_at is None

        # Re-running at a later time delivers only the newly due job, never duplicates.
        assert reports.deliver_due(db, "reports", now=200) == 1
        assert reports.deliver_due(db, "reports", now=201) == 0

    def test_deliver_due_delivers_all_jobs_across_any_batch_count(
        self, db: sqlite3.Connection
    ) -> None:
        for i in range(25):
            reports.schedule(db, f"Job {i}", 100 + i)

        delivered = reports.deliver_due(db, "reports", now=500)
        assert delivered == 25
        assert reports.summary(db) == {"delivered": 25, "pending": 0}


class TestArchiveExport:
    def test_export_to_sink_skips_callback_when_empty(
        self, db: sqlite3.Connection
    ) -> None:
        batches: list[list[tuple[int, str, int]]] = []
        reports.export_to_sink(db, batches.append)
        assert batches == []

    def test_export_to_sink_splits_records_by_export_batch_size(
        self, db: sqlite3.Connection
    ) -> None:
        total_rows = reports.EXPORT_BATCH_SIZE * 2 + 7
        for i in range(total_rows):
            reports.schedule(db, f"Item {i + 1}", 1000 + i)

        batches: list[list[tuple[int, str, int]]] = []
        reports.export_to_sink(db, batches.append)

        assert [len(batch) for batch in batches] == [
            reports.EXPORT_BATCH_SIZE,
            reports.EXPORT_BATCH_SIZE,
            7,
        ]
        flattened = [row for batch in batches for row in batch]
        assert len(flattened) == total_rows
        assert [row[0] for row in flattened] == list(range(1, total_rows + 1))


class TestSummaryGeneration:
    def test_summary_counts_pending_and_delivered_accurately(
        self, db: sqlite3.Connection
    ) -> None:
        assert reports.summary(db) == {"delivered": 0, "pending": 0}

        reports.schedule(db, "R1", 100)
        reports.schedule(db, "R2", 100)
        reports.schedule(db, "R3", 300)
        assert reports.summary(db) == {"delivered": 0, "pending": 3}

        reports.deliver_due(db, "reports", now=150)
        assert reports.summary(db) == {"delivered": 2, "pending": 1}

        reports.deliver_due(db, "reports", now=300)
        assert reports.summary(db) == {"delivered": 3, "pending": 0}
