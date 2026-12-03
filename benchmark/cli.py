"""CLI for initializing a benchmark database, collecting PR reviews, and exporting results."""

import argparse
from collections.abc import Callable
from contextlib import closing
from dataclasses import asdict
import json
from pathlib import Path
import sys
from typing import Any

from benchmark.cases import discover_case_fixtures
from benchmark.collector import ReviewCollector, export_attempt_results, export_run_results
from benchmark.db import initialize_database
from benchmark.errors import BenchmarkError, ValidationError
from benchmark.github_client import GitHubClient, RestGitHubClient
from benchmark.models import AttemptStatus, ContextMode
from benchmark.repository import BenchmarkRepository


def _json_default(value: Any) -> Any:
    if hasattr(value, "value"):
        return value.value
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Initialize, collect, and export benchmark state.")
    parser.add_argument("--db", type=Path, default=Path("benchmark.sqlite"))
    subparsers = parser.add_subparsers(dest="command", required=True)

    init_cmd = subparsers.add_parser("init", help="Initialize database and optionally sync cases.")
    init_cmd.add_argument("--sync-cases", action="store_true")

    subparsers.add_parser("list-runs", help="List recorded benchmark runs.")

    inspect_cmd = subparsers.add_parser("inspect-run", help="Inspect one benchmark run.")
    inspect_cmd.add_argument("run_id")

    collect_cmd = subparsers.add_parser(
        "collect", help="Collect PR review surfaces for one provisioned attempt."
    )
    collect_cmd.add_argument("attempt_id")
    collect_cmd.add_argument("--timeout-seconds", type=float, default=600.0)
    collect_cmd.add_argument(
        "--settling-seconds", type=float, default=ReviewCollector.DEFAULT_SETTLING_SECONDS
    )
    collect_cmd.add_argument("--poll-interval-seconds", type=float, default=5.0)
    collect_cmd.add_argument("--max-polls", type=int, default=1)
    collect_cmd.add_argument("--finalize-attempt", action="store_true")

    export_cmd = subparsers.add_parser(
        "export", help="Export collected observations and first-response artifacts as deterministic JSON."
    )
    target_group = export_cmd.add_mutually_exclusive_group(required=True)
    target_group.add_argument("--run-id")
    target_group.add_argument("--attempt-id")
    export_cmd.add_argument(
        "--context-mode",
        choices=[m.value for m in ContextMode],
        default=None,
    )
    export_cmd.add_argument(
        "--provider",
        action="append",
        dest="providers",
        default=None,
        help="Optional provider_id filter for --run-id exports (repeatable).",
    )
    export_cmd.add_argument(
        "--exclude-status",
        action="append",
        dest="exclude_statuses",
        choices=[s.value for s in AttemptStatus],
        default=None,
        help="Optional attempt status to exclude from --run-id exports (repeatable).",
    )
    export_cmd.add_argument("--output", type=Path, default=None)
    return parser


def main(
    argv: list[str] | None = None,
    *,
    github_factory: Callable[[], GitHubClient] | None = None,
) -> int:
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
            elif args.command == "collect":
                client = github_factory() if github_factory is not None else RestGitHubClient()
                collector = ReviewCollector(conn, client)
                res = collector.collect_until_complete(
                    args.attempt_id,
                    timeout_seconds=args.timeout_seconds,
                    settling_seconds=args.settling_seconds,
                    poll_interval_seconds=args.poll_interval_seconds,
                    max_polls=args.max_polls,
                    finalize_attempt=args.finalize_attempt,
                )
                print(
                    json.dumps(
                        {
                            "attempt_id": args.attempt_id,
                            "collection_status": res.checkpoint.collection_status.value,
                            "provider_responded": res.provider_responded,
                            "first_response_captured": res.first_response_captured,
                            "first_response_artifact_id": res.checkpoint.first_response_artifact_id,
                            "settling_deadline_at": res.checkpoint.settling_deadline_at,
                            "new_observations": res.new_observation_count,
                            "updated_observations": res.updated_observation_count,
                        },
                        sort_keys=True,
                    )
                )
            elif args.command == "export":
                if args.attempt_id is not None:
                    if args.providers is not None or args.exclude_statuses is not None:
                        raise ValidationError(
                            "--provider and --exclude-status can only be used with --run-id."
                        )
                    payload = export_attempt_results(conn, args.attempt_id)
                else:
                    payload = export_run_results(
                        conn,
                        run_id=args.run_id,
                        context_mode=args.context_mode,
                        provider_ids=args.providers,
                        exclude_statuses=args.exclude_statuses,
                    )
                rendered = json.dumps(payload, sort_keys=True, indent=2, default=_json_default) + "\n"
                if args.output is not None:
                    args.output.write_text(rendered, encoding="utf-8")
                else:
                    print(rendered, end="")
    except BenchmarkError as error:
        print(str(error), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
