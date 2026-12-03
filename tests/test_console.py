"""End-to-end CLI tests for console.py using isolated temporary databases."""

import json
from pathlib import Path
import subprocess
import sys


REPO_ROOT = Path(__file__).resolve().parents[1]


def run_console_bytes(db_path: Path, *args: str) -> bytes:
    result = subprocess.run(
        [sys.executable, str(REPO_ROOT / "console.py"), "--db", str(db_path), *args],
        check=True,
        capture_output=True,
    )
    return result.stdout


def run_console(db_path: Path, *args: str) -> str:
    return run_console_bytes(db_path, *args).decode("utf-8")


def test_console_end_to_end_workflow(tmp_path: Path) -> None:
    db_path = tmp_path / "cli.sqlite"

    first_id = run_console(db_path, "schedule", "Weekly orders", "100").strip()
    second_id = run_console(db_path, "schedule", "Monthly digest", "200").strip()
    assert (first_id, second_id) == ("1", "2")

    delivered = run_console(db_path, "work", "--queue", "reports", "--now", "150").strip()
    assert delivered == "1"

    summary = json.loads(run_console(db_path, "summary"))
    assert summary == {"delivered": 1, "pending": 1}

    page1 = json.loads(run_console(db_path, "history", "--limit", "1"))
    assert page1 == {"rows": [[2, "Monthly digest", 200]], "next_cursor": 2}

    page2 = json.loads(
        run_console(db_path, "history", "--limit", "1", "--cursor", str(page1["next_cursor"]))
    )
    assert page2 == {"rows": [[1, "Weekly orders", 100]], "next_cursor": None}

    raw_csv = run_console_bytes(db_path, "export").decode("utf-8")
    if sys.platform == "win32":
        # Existing fixture behavior: console.py passes sys.stdout (text newline
        # translation enabled) to csv.writer (CRLF), producing \r\r\n on Windows.
        assert "\r\r\n" in raw_csv
        normalized_csv = raw_csv.replace("\r\r\n", "\r\n")
    else:
        assert "\r\r\n" not in raw_csv
        normalized_csv = raw_csv
    assert normalized_csv == (
        "id,report,scheduled_at\r\n"
        "1,Weekly orders,100\r\n"
        "2,Monthly digest,200\r\n"
    )

    archive_lines = run_console(db_path, "archive").strip().splitlines()
    assert len(archive_lines) == 1
    assert json.loads(archive_lines[0]) == [
        [1, "Weekly orders", 100],
        [2, "Monthly digest", 200],
    ]
