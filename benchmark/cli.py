"""Minimal CLI for initializing a benchmark database and inspecting runs."""

import argparse
from contextlib import closing
from dataclasses import asdict
import json
from pathlib import Path
import sys
from typing import Any

from benchmark.cases import discover_case_fixtures
from benchmark.db import initialize_database
from benchmark.errors import BenchmarkError
from benchmark.repository import BenchmarkRepository


def _json_default(value: Any) -> Any:
    if hasattr(value, "value"):
        return value.value
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Initialize and inspect benchmark state.")
    parser.add_argument("--db", type=Path, default=Path("benchmark.sqlite"))
    subparsers = parser.add_subparsers(dest="command", required=True)

    init_cmd = subparsers.add_parser("init", help="Initialize database and optionally sync cases.")
    init_cmd.add_argument("--sync-cases", action="store_true")

    subparsers.add_parser("list-runs", help="List recorded benchmark runs.")

    inspect_cmd = subparsers.add_parser("inspect-run", help="Inspect one benchmark run.")
    inspect_cmd.add_argument("run_id")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        with closing(initialize_database(args.db)) as conn:
            repo = BenchmarkRepository(conn)
            if args.command == "init":
                registered = 0
                if args.sync_cases:
                    fixtures = discover_case_fixtures()
                    for fixture in fixtures:
                        repo.register_case_fixture(fixture)
                    registered = len(fixtures)
                version = conn.execute("PRAGMA user_version").fetchone()[0]
                print(json.dumps({"schema_version": version, "synced_cases": registered}))
            elif args.command == "list-runs":
                runs = [asdict(run) for run in repo.list_runs()]
                print(json.dumps(runs, default=_json_default))
            elif args.command == "inspect-run":
                run = repo.get_run(args.run_id)
                attempts = [asdict(a) for a in repo.list_attempts(run_id=args.run_id)]
                print(
                    json.dumps(
                        {"run": asdict(run), "attempts": attempts},
                        default=_json_default,
                    )
                )
    except BenchmarkError as error:
        print(str(error), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
