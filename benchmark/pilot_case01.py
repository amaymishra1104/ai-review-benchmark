"""Supervised live Case 01 (code_only) pilot driver.

Do not run against live GitHub without explicit authorization and a configured
GITHUB_TOKEN / GH_TOKEN environment variable.
"""

import argparse
from collections.abc import Callable
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import sys
from typing import Any

from benchmark.cases import load_case_fixture
from benchmark.collector import ReviewCollector, export_run_results
from benchmark.db import initialize_database
from benchmark.equivalence import (
    PINNED_PILOT_BASE_COMMIT,
    PINNED_PILOT_CASE_COMMITS,
    get_equivalence_record,
)
from benchmark.errors import BenchmarkError, ValidationError
from benchmark.fingerprint import assert_no_secrets, sanitize_error_message
from benchmark.github_client import GitHubClient, RestGitHubClient, default_token_provider
from benchmark.models import AttemptStatus, ContextMode, TERMINAL_REPO_LIFECYCLE_STATES
from benchmark.provisioner import BenchmarkProvisioner
from benchmark.repository import BenchmarkRepository


PILOT_CASE_ID = "01"
PILOT_CONTEXT_MODE = ContextMode.CODE_ONLY
PILOT_PROVIDERS: tuple[tuple[str, str], ...] = (
    ("coderabbit", "CodeRabbit"),
    ("greptile", "Greptile"),
    ("proofline", "Proofline"),
)


def _load_provider_configs(
    config_path: Path | None,
    *,
    verify_apps_via_api: bool,
    verified_by: str | None,
) -> dict[str, dict[str, Any]]:
    raw_overrides: dict[str, Any] = {}
    if config_path is not None:
        loaded = json.loads(config_path.read_text(encoding="utf-8"))
        if not isinstance(loaded, dict):
            raise ValidationError("Provider config JSON file must contain a top-level object.")
        assert_no_secrets(loaded, path="pilot.provider_config")
        raw_overrides = loaded

    if not verify_apps_via_api and (not verified_by or not verified_by.strip()):
        raise ValidationError(
            "Pass --verified-by <operator> for manual GitHub App access verification "
            "(recommended when using a standard PAT), or explicitly pass --verify-apps-via-api."
        )

    configs: dict[str, dict[str, Any]] = {}
    for pid, _ in PILOT_PROVIDERS:
        entry = raw_overrides.get(pid, {})
        if not isinstance(entry, dict):
            raise ValidationError(f"Provider config for {pid!r} must be an object.")
        cfg: dict[str, Any] = dict(entry)
        if not verify_apps_via_api:
            # Move any single 'app_slug' into 'app_slugs' so Provisioner uses manual app-access
            # verification (avoiding PAT incompatibilities with /user/installations) while
            # ProviderIdentityMatcher can still match configured check-run app slugs.
            single_slug = cfg.pop("app_slug", None)
            slugs = [str(s) for s in cfg.get("app_slugs", [])]
            if isinstance(single_slug, str) and single_slug.strip() and single_slug not in slugs:
                slugs.append(single_slug.strip())
            if slugs:
                cfg["app_slugs"] = slugs
            cfg["app_access_mode"] = "manual"
            cfg["manual_app_access_verified"] = True
            cfg["app_access_verified_by"] = verified_by.strip()  # type: ignore[union-attr]
        elif not isinstance(cfg.get("app_slug"), str) or not str(cfg.get("app_slug")).strip():
            raise ValidationError(
                f"--verify-apps-via-api requires non-empty 'app_slug' in --provider-config for {pid!r}."
            )
        assert_no_secrets(cfg, path=f"provider.{pid}.config")
        configs[pid] = cfg
    return configs


def _is_pilot_context_attempt(provisioner: BenchmarkProvisioner, attempt: Any) -> bool:
    prov_repo = provisioner.get_repo_for_attempt(attempt.attempt_id)
    if prov_repo is not None:
        return prov_repo.context_mode == PILOT_CONTEXT_MODE
    meta_mode = attempt.metadata.get("context_mode")
    return meta_mode is None or meta_mode == PILOT_CONTEXT_MODE.value


def _resolve_or_create_attempt(
    repo: BenchmarkRepository,
    provisioner: BenchmarkProvisioner,
    *,
    run_id: str,
    provider_id: str,
    retry_failed: bool,
    worker_id: str,
) -> Any:
    existing = [
        att
        for att in repo.list_attempts(
            run_id=run_id,
            provider_id=provider_id,
            case_id=PILOT_CASE_ID,
        )
        if _is_pilot_context_attempt(provisioner, att)
    ]
    if existing:
        attempt = existing[-1]
    else:
        attempt = repo.create_attempt(
            run_id=run_id,
            provider_id=provider_id,
            case_id=PILOT_CASE_ID,
            context_mode=PILOT_CONTEXT_MODE.value,
            base_commit=PINNED_PILOT_BASE_COMMIT,
            head_commit=PINNED_PILOT_CASE_COMMITS[PILOT_CASE_ID],
            metadata={"context_mode": PILOT_CONTEXT_MODE.value},
        )
    if attempt.status == AttemptStatus.PENDING:
        return repo.claim_attempt(attempt.attempt_id, worker_id=worker_id)
    if attempt.status in {AttemptStatus.FAILED, AttemptStatus.TIMED_OUT, AttemptStatus.QUOTA_STOPPED}:
        if not retry_failed:
            raise ValidationError(
                f"Existing attempt {attempt.attempt_id!r} for {provider_id!r} is in terminal status "
                f"{attempt.status.value!r}. Re-run with --retry-failed to create a fresh attempt & repo."
            )
        retried = repo.retry_attempt(attempt.attempt_id)
        return repo.claim_attempt(retried.attempt_id, worker_id=worker_id)
    return attempt


def _format_collect_command(args: argparse.Namespace, db_path: Path, attempt_id: str) -> str:
    return (
        f"python -m benchmark.cli --db {db_path} collect {attempt_id} "
        f"--settling-seconds {args.settling_seconds} --timeout-seconds {args.timeout_seconds} "
        f"--poll-interval-seconds {args.poll_interval_seconds} --max-polls {args.max_polls} "
        "--finalize-attempt"
    )


def _resolve_github_client(github_factory: Callable[[], GitHubClient] | None) -> GitHubClient:
    if github_factory is not None:
        return github_factory()
    # Validate environment credentials upfront without logging or persisting the secret token.
    _ = default_token_provider()
    return RestGitHubClient()


def run_provision(
    args: argparse.Namespace,
    *,
    github_factory: Callable[[], GitHubClient] | None = None,
) -> dict[str, Any]:
    github = _resolve_github_client(github_factory)
    provider_configs = _load_provider_configs(
        args.provider_config,
        verify_apps_via_api=args.verify_apps_via_api,
        verified_by=args.verified_by,
    )
    db_path: Path = args.db

    with closing(initialize_database(db_path)) as conn:
        repo = BenchmarkRepository(conn)
        repo.register_case_fixture(load_case_fixture(PILOT_CASE_ID))

        if args.run_id is not None:
            try:
                run = repo.get_run(args.run_id)
            except BenchmarkError:
                run = repo.create_run(
                    run_id=args.run_id,
                    config={
                        "pilot": "case-01",
                        "case_id": PILOT_CASE_ID,
                        "context_mode": PILOT_CONTEXT_MODE.value,
                    },
                    description="Supervised Case 01 code_only pilot",
                )
        else:
            run = repo.create_run(
                config={
                    "pilot": "case-01",
                    "case_id": PILOT_CASE_ID,
                    "context_mode": PILOT_CONTEXT_MODE.value,
                },
                description="Supervised Case 01 code_only pilot",
            )

        for pid, pname in PILOT_PROVIDERS:
            repo.register_provider(provider_id=pid, name=pname, config=provider_configs[pid])

        provisioner = BenchmarkProvisioner(conn, github)
        results: list[dict[str, Any]] = []
        collect_commands: list[str] = []
        had_failure = False

        for pid, _ in PILOT_PROVIDERS:
            attempt = None
            try:
                attempt = _resolve_or_create_attempt(
                    repo,
                    provisioner,
                    run_id=run.run_id,
                    provider_id=pid,
                    retry_failed=args.retry_failed,
                    worker_id=f"pilot-01-{pid}",
                )
                if attempt.status == AttemptStatus.COMPLETED:
                    repo_rec = provisioner.get_repo_for_attempt(attempt.attempt_id)
                    pr_rec = provisioner.get_pr_for_attempt(attempt.attempt_id)
                    eq_rec = get_equivalence_record(conn, attempt.attempt_id)
                    results.append(
                        {
                            "provider_id": pid,
                            "attempt_id": attempt.attempt_id,
                            "attempt_number": attempt.attempt_number,
                            "status": "completed",
                            "repo_full_name": repo_rec.full_name if repo_rec else None,
                            "repo_url": f"https://github.com/{repo_rec.full_name}" if repo_rec else None,
                            "pr_number": pr_rec.pr_number if pr_rec else None,
                            "pr_url": pr_rec.pr_url if pr_rec else None,
                            "head_commit": pr_rec.head_commit if pr_rec else None,
                            "equivalence_id": eq_rec.equivalence_id if eq_rec else None,
                            "collect_command": None,
                        }
                    )
                    continue

                prov_res = provisioner.provision_attempt(
                    attempt.attempt_id,
                    owner=args.owner,
                    context_mode=PILOT_CONTEXT_MODE,
                    expected_base_commit=PINNED_PILOT_BASE_COMMIT,
                    expected_head_commit=PINNED_PILOT_CASE_COMMITS[PILOT_CASE_ID],
                )
                pr_url = prov_res.pr.pr_url if prov_res.pr else None
                pr_number = prov_res.pr.pr_number if prov_res.pr else None
                cmd = _format_collect_command(args, db_path, attempt.attempt_id)
                collect_commands.append(cmd)
                results.append(
                    {
                        "provider_id": pid,
                        "attempt_id": attempt.attempt_id,
                        "attempt_number": attempt.attempt_number,
                        "status": "awaiting_app_access" if prov_res.awaiting_app_access else "provisioned",
                        "repo_full_name": prov_res.repo.full_name,
                        "repo_url": f"https://github.com/{prov_res.repo.full_name}",
                        "pr_number": pr_number,
                        "pr_url": pr_url,
                        "head_commit": prov_res.pr.head_commit if prov_res.pr else None,
                        "equivalence_id": prov_res.equivalence.equivalence_id if prov_res.equivalence else None,
                        "collect_command": cmd,
                    }
                )
            except BenchmarkError as exc:
                had_failure = True
                sanitized_msg = sanitize_error_message(str(exc))
                if attempt is not None and attempt.status == AttemptStatus.RUNNING:
                    repo_rec = provisioner.get_repo_for_attempt(attempt.attempt_id)
                    if repo_rec is not None and repo_rec.lifecycle_state in TERMINAL_REPO_LIFECYCLE_STATES:
                        repo.fail_attempt(
                            attempt.attempt_id,
                            error_category=type(exc).__name__,
                            error_message=sanitized_msg,
                        )
                results.append(
                    {
                        "provider_id": pid,
                        "attempt_id": attempt.attempt_id if attempt is not None else None,
                        "attempt_number": attempt.attempt_number if attempt is not None else None,
                        "status": "error",
                        "error_category": type(exc).__name__,
                        "error_message": sanitized_msg,
                    }
                )
                if not args.continue_on_error:
                    break

        export_cmd = (
            f"python -m benchmark.cli --db {db_path} export --run-id {run.run_id} "
            f"--context-mode {PILOT_CONTEXT_MODE.value} --output {args.export_output}"
        )
        return {
            "run_id": run.run_id,
            "case_id": PILOT_CASE_ID,
            "context_mode": PILOT_CONTEXT_MODE.value,
            "db": str(db_path),
            "had_failure": had_failure,
            "attempts": results,
            "sequential_collect_commands": collect_commands,
            "export_command": export_cmd,
        }


def run_collect_and_export(
    args: argparse.Namespace,
    *,
    github_factory: Callable[[], GitHubClient] | None = None,
) -> dict[str, Any]:
    github = _resolve_github_client(github_factory)
    with closing(initialize_database(args.db)) as conn:
        repo = BenchmarkRepository(conn)
        repo.get_run(args.run_id)
        provisioner = BenchmarkProvisioner(conn, github)
        collector = ReviewCollector(conn, github)
        attempts = []
        for att in repo.list_attempts(run_id=args.run_id, status=AttemptStatus.RUNNING):
            if att.case_id != PILOT_CASE_ID:
                continue
            prov_repo = provisioner.get_repo_for_attempt(att.attempt_id)
            prov_pr = provisioner.get_pr_for_attempt(att.attempt_id)
            if (
                prov_repo is not None
                and prov_repo.context_mode == PILOT_CONTEXT_MODE
                and prov_pr is not None
            ):
                attempts.append(att)
        attempts.sort(key=lambda a: (a.provider_id, a.attempt_number, a.attempt_id))
        collected = []
        for att in attempts:
            res = collector.collect_until_complete(
                att.attempt_id,
                timeout_seconds=args.timeout_seconds,
                settling_seconds=args.settling_seconds,
                poll_interval_seconds=args.poll_interval_seconds,
                max_polls=args.max_polls,
                finalize_attempt=True,
            )
            collected.append(
                {
                    "provider_id": att.provider_id,
                    "attempt_id": att.attempt_id,
                    "collection_status": res.checkpoint.collection_status.value,
                    "first_response_artifact_id": res.checkpoint.first_response_artifact_id,
                    "unclassified_count": res.checkpoint.unclassified_count,
                }
            )
        exported = export_run_results(
            conn, run_id=args.run_id, context_mode=PILOT_CONTEXT_MODE
        )
        args.export_output.write_text(
            json.dumps(exported, sort_keys=True, indent=2) + "\n", encoding="utf-8"
        )
        return {
            "run_id": args.run_id,
            "collected": collected,
            "export_output": str(args.export_output),
        }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Supervised Case 01 (code_only) live benchmark pilot driver."
    )
    sub = parser.add_subparsers(dest="stage", required=True)

    prov = sub.add_parser(
        "provision",
        help="Initialize pilot DB, verify equivalence, and provision isolated Case 01 PRs.",
    )
    prov.add_argument("--db", type=Path, required=True)
    prov.add_argument("--owner", required=True, help="Target GitHub user or organization login.")
    prov.add_argument("--run-id", default=None, help="Optional fixed run_id for deterministic resume.")
    prov.add_argument(
        "--provider-config",
        type=Path,
        default=None,
        help="Optional JSON file mapping coderabbit/greptile/proofline to non-secret config dicts.",
    )
    prov.add_argument(
        "--verified-by",
        default=None,
        help="Operator identifier confirming manual GitHub App access verification.",
    )
    prov.add_argument(
        "--verify-apps-via-api",
        action="store_true",
        help="Query /user/installations via API (requires a user-to-server token, not a standard PAT).",
    )
    prov.add_argument("--retry-failed", action="store_true")
    prov.add_argument("--continue-on-error", action="store_true")
    prov.add_argument("--settling-seconds", type=float, default=30.0)
    prov.add_argument("--timeout-seconds", type=float, default=600.0)
    prov.add_argument("--poll-interval-seconds", type=float, default=10.0)
    prov.add_argument("--max-polls", type=int, default=90)
    prov.add_argument("--export-output", type=Path, default=Path("pilot_case01_code_only.json"))

    ce = sub.add_parser(
        "collect-export",
        help="Sequentially collect all running Case 01 attempts for a run and export JSON.",
    )
    ce.add_argument("--db", type=Path, required=True)
    ce.add_argument("--run-id", required=True)
    ce.add_argument("--settling-seconds", type=float, default=30.0)
    ce.add_argument("--timeout-seconds", type=float, default=600.0)
    ce.add_argument("--poll-interval-seconds", type=float, default=10.0)
    ce.add_argument("--max-polls", type=int, default=90)
    ce.add_argument("--export-output", type=Path, default=Path("pilot_case01_code_only.json"))
    return parser


def main(
    argv: list[str] | None = None,
    *,
    github_factory: Callable[[], GitHubClient] | None = None,
) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.stage == "provision":
            summary = run_provision(args, github_factory=github_factory)
            print(json.dumps(summary, indent=2, sort_keys=True))
            return 1 if summary["had_failure"] else 0
        summary = run_collect_and_export(args, github_factory=github_factory)
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 0
    except BenchmarkError as exc:
        print(sanitize_error_message(str(exc)), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
