"""Offline end-to-end verification tests for benchmark.pilot_case01."""

from contextlib import closing
import json
import logging
from pathlib import Path
import sqlite3
from typing import Any

import pytest

from benchmark.cli import main as benchmark_cli_main
from benchmark.collector import export_run_results
from benchmark.db import initialize_database
from benchmark.github_client import FakeGitHubClient, GitHubAPIError
from benchmark.models import AttemptStatus, ContextMode, IdentityClassification, RepoLifecycleState
from benchmark.pilot_case01 import (
    PILOT_CASE_ID,
    PILOT_PROVIDERS,
    main as pilot_main,
)
from benchmark.provisioner import BenchmarkProvisioner
from benchmark.repository import BenchmarkRepository


PROVIDER_CONFIG = {
    "coderabbit": {
        "app_slug": "coderabbitai",
        "bot_logins": ["coderabbitai[bot]"],
        "placeholder_phrases": ["Currently processing new changes"],
    },
    "greptile": {
        "app_slugs": ["greptile-apps"],
        "bot_logins": ["greptile-apps[bot]"],
        "check_run_names": ["Greptile Review"],
    },
    "proofline": {
        "app_slug": "proofline-ai",
        "bot_logins": ["proofline[bot]"],
        "check_run_names": ["Proofline Review"],
    },
}


def _write_provider_config(tmp_path: Path, data: dict[str, Any] | None = None) -> Path:
    cfg_path = tmp_path / "pilot_providers.json"
    cfg_path.write_text(
        json.dumps(PROVIDER_CONFIG if data is None else data, indent=2),
        encoding="utf-8",
    )
    return cfg_path


def _provision_common_args(
    db_path: Path,
    cfg_path: Path,
    *,
    run_id: str = "pilot-01-test",
    verified_by: str = "operator-alice",
    extra: list[str] | None = None,
) -> list[str]:
    argv = [
        "provision",
        "--db",
        str(db_path),
        "--owner",
        "test-owner",
        "--run-id",
        run_id,
        "--verified-by",
        verified_by,
        "--provider-config",
        str(cfg_path),
    ]
    if extra:
        argv.extend(extra)
    return argv


class _TransientRepoFailureGitHub(FakeGitHubClient):
    """FakeGitHubClient that fails create_private_repo once for a target provider."""

    def __init__(self, *, fail_provider_token: str, secret_to_embed: str = "", **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.fail_provider_token = fail_provider_token
        self.secret_to_embed = secret_to_embed
        self.should_fail = True

    def create_private_repo(
        self,
        name: str,
        *,
        owner: str | None = None,
        description: str = "",
    ):
        if self.should_fail and self.fail_provider_token in name:
            self.should_fail = False
            suffix = f" Bearer {self.secret_to_embed}" if self.secret_to_embed else ""
            raise GitHubAPIError(
                f"Simulated transient failure creating {name}{suffix}",
                status_code=503,
            )
        return super().create_private_repo(name, owner=owner, description=description)


def test_pilot_provision_workflow(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    db_path = tmp_path / "pilot.sqlite"
    cfg_path = _write_provider_config(tmp_path)
    github = FakeGitHubClient(default_owner="test-owner")

    exit_code = pilot_main(
        _provision_common_args(db_path, cfg_path),
        github_factory=lambda: github,
    )
    assert exit_code == 0

    summary = json.loads(capsys.readouterr().out)
    assert summary["run_id"] == "pilot-01-test"
    assert summary["case_id"] == PILOT_CASE_ID
    assert summary["context_mode"] == ContextMode.CODE_ONLY.value
    assert summary["had_failure"] is False
    assert len(summary["attempts"]) == 3
    assert len(summary["sequential_collect_commands"]) == 3
    assert "--run-id pilot-01-test" in summary["export_command"]

    repos_by_provider = {item["provider_id"]: item for item in summary["attempts"]}
    assert set(repos_by_provider) == {pid for pid, _ in PILOT_PROVIDERS}
    assert len({item["repo_full_name"] for item in summary["attempts"]}) == 3

    with closing(initialize_database(db_path)) as conn:
        repo = BenchmarkRepository(conn)
        assert [c.case_id for c in repo.list_cases()] == ["01"]
        assert len(repo.list_providers()) == 3
        db_attempts = repo.list_attempts(run_id="pilot-01-test", case_id="01")
        assert len(db_attempts) == 3
        for att in db_attempts:
            assert att.status == AttemptStatus.RUNNING
            assert att.metadata["worker_id"] == f"pilot-01-{att.provider_id}"

        for item in summary["attempts"]:
            assert item["status"] == "provisioned"
            assert item["pr_number"] == 1
            assert item["repo_url"] == f"https://github.com/{item['repo_full_name']}"
            assert item["equivalence_id"] is not None
            remote_repo = github.get_repo("test-owner", item["repo_full_name"].split("/", 1)[1])
            assert remote_repo.private is True
            prs = github.list_pull_requests(item["repo_full_name"])
            assert len(prs) == 1
            assert prs[0].head_sha == item["head_commit"]

            row = conn.execute(
                "SELECT * FROM pr_equivalence_records WHERE equivalence_id = ?",
                (item["equivalence_id"],),
            ).fetchone()
            assert row is not None
            assert row["attempt_id"] == item["attempt_id"]
            assert row["context_mode"] == ContextMode.CODE_ONLY.value
            assert row["head_commit_sha"] == item["head_commit"]
            assert json.loads(row["changed_files_json"]) == ["reports.py"]

        # Verify all 3 providers received identical equivalence hashes.
        eq_all = conn.execute("SELECT * FROM pr_equivalence_records").fetchall()
        assert len(eq_all) == 3
        assert len({r["patch_sha256"] for r in eq_all}) == 1
        assert len({r["head_tree_manifest_sha256"] for r in eq_all}) == 1
        assert len({r["pr_title_sha256"] for r in eq_all}) == 1
        assert len({r["pr_body_sha256"] for r in eq_all}) == 1


def test_pilot_resume_reuses_attempts_and_repos_without_duplicates(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    db_path = tmp_path / "resume.sqlite"
    cfg_path = _write_provider_config(tmp_path)
    github = FakeGitHubClient(default_owner="test-owner")

    assert (
        pilot_main(
            _provision_common_args(db_path, cfg_path, run_id="pilot-resume", verified_by="alice"),
            github_factory=lambda: github,
        )
        == 0
    )
    first_summary = json.loads(capsys.readouterr().out)
    first_by_pid = {item["provider_id"]: item for item in first_summary["attempts"]}

    # Resume using the same run_id (even with a different verified_by audit label).
    assert (
        pilot_main(
            _provision_common_args(db_path, cfg_path, run_id="pilot-resume", verified_by="bob"),
            github_factory=lambda: github,
        )
        == 0
    )
    second_summary = json.loads(capsys.readouterr().out)
    second_by_pid = {item["provider_id"]: item for item in second_summary["attempts"]}

    for pid, _ in PILOT_PROVIDERS:
        assert second_by_pid[pid]["attempt_id"] == first_by_pid[pid]["attempt_id"]
        assert second_by_pid[pid]["attempt_number"] == 1
        assert second_by_pid[pid]["repo_full_name"] == first_by_pid[pid]["repo_full_name"]
        assert second_by_pid[pid]["pr_url"] == first_by_pid[pid]["pr_url"]
        assert second_by_pid[pid]["equivalence_id"] == first_by_pid[pid]["equivalence_id"]
        assert len(github.list_pull_requests(first_by_pid[pid]["repo_full_name"])) == 1

    with closing(initialize_database(db_path)) as conn:
        repo = BenchmarkRepository(conn)
        assert len(repo.list_attempts(run_id="pilot-resume")) == 3


def test_pilot_failure_recovery_continue_on_error_and_retry(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    db_path = tmp_path / "recovery.sqlite"
    cfg_path = _write_provider_config(tmp_path)
    github = _TransientRepoFailureGitHub(fail_provider_token="greptile", default_owner="test-owner")

    exit_code = pilot_main(
        _provision_common_args(
            db_path, cfg_path, run_id="pilot-recover", extra=["--continue-on-error"]
        ),
        github_factory=lambda: github,
    )
    assert exit_code == 1
    partial = json.loads(capsys.readouterr().out)
    assert partial["had_failure"] is True
    by_pid = {item["provider_id"]: item for item in partial["attempts"]}
    assert by_pid["coderabbit"]["status"] == "provisioned"
    assert by_pid["greptile"]["status"] == "error"
    assert by_pid["greptile"]["attempt_id"] is not None
    assert by_pid["proofline"]["status"] == "provisioned"

    # Resuming after transient failure completes greptile in place without recreating others.
    assert (
        pilot_main(
            _provision_common_args(db_path, cfg_path, run_id="pilot-recover"),
            github_factory=lambda: github,
        )
        == 0
    )
    resumed = json.loads(capsys.readouterr().out)
    resumed_by_pid = {item["provider_id"]: item for item in resumed["attempts"]}
    assert resumed_by_pid["greptile"]["status"] == "provisioned"
    assert resumed_by_pid["greptile"]["attempt_id"] == by_pid["greptile"]["attempt_id"]
    first_greptile_repo = resumed_by_pid["greptile"]["repo_full_name"]

    # Simulate a terminal attempt failure on greptile and verify --retry-failed creates attempt #2 & new repo.
    with closing(initialize_database(db_path)) as conn:
        repo = BenchmarkRepository(conn)
        repo.fail_attempt(
            resumed_by_pid["greptile"]["attempt_id"],
            error_category="timeout",
            error_message="Provider did not respond before manual fail",
        )

    # Without --retry-failed, pilot should refuse to proceed on terminal failure.
    assert (
        pilot_main(
            _provision_common_args(db_path, cfg_path, run_id="pilot-recover"),
            github_factory=lambda: github,
        )
        == 1
    )
    capsys.readouterr()

    # With --retry-failed, greptile gets attempt #2 and a brand-new isolated private repo.
    assert (
        pilot_main(
            _provision_common_args(
                db_path, cfg_path, run_id="pilot-recover", extra=["--retry-failed"]
            ),
            github_factory=lambda: github,
        )
        == 0
    )
    retried = json.loads(capsys.readouterr().out)
    retried_by_pid = {item["provider_id"]: item for item in retried["attempts"]}
    assert retried_by_pid["greptile"]["attempt_id"] != resumed_by_pid["greptile"]["attempt_id"]
    assert retried_by_pid["greptile"]["attempt_number"] == 2
    assert retried_by_pid["greptile"]["repo_full_name"] != first_greptile_repo
    assert retried_by_pid["coderabbit"]["repo_full_name"] == by_pid["coderabbit"]["repo_full_name"]
    assert retried_by_pid["proofline"]["repo_full_name"] == by_pid["proofline"]["repo_full_name"]


def test_pilot_collection_and_export_with_attribution_and_context_isolation(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    db_path = tmp_path / "collect.sqlite"
    cfg_path = _write_provider_config(tmp_path)
    export_path = tmp_path / "exported_case01.json"
    github = FakeGitHubClient(default_owner="test-owner")

    assert (
        pilot_main(
            _provision_common_args(db_path, cfg_path, run_id="pilot-collect"),
            github_factory=lambda: github,
        )
        == 0
    )
    prov_summary = json.loads(capsys.readouterr().out)
    by_pid = {item["provider_id"]: item for item in prov_summary["attempts"]}

    # Seed distinct mocked provider review surfaces and one unknown human/unrecognized actor.
    cr = by_pid["coderabbit"]
    github.add_pr_review(
        cr["repo_full_name"],
        cr["pr_number"],
        user_login="coderabbitai[bot]",
        user_id=1001,
        body="Summary from CodeRabbit",
        submitted_at="2026-12-03T12:00:10Z",
    )
    github.add_review_comment(
        cr["repo_full_name"],
        cr["pr_number"],
        user_login="coderabbitai[bot]",
        user_id=1001,
        body="Use parameterized query on line 10",
        path="reports.py",
        line=10,
        created_at="2026-12-03T12:00:11Z",
    )
    github.add_issue_comment(
        cr["repo_full_name"],
        cr["pr_number"],
        user_login="random-bystander",
        user_id=9999,
        user_type="User",
        body="Unclassified external comment",
        created_at="2026-12-03T12:00:12Z",
    )

    gr = by_pid["greptile"]
    github.add_issue_comment(
        gr["repo_full_name"],
        gr["pr_number"],
        user_login="greptile-apps[bot]",
        user_id=2002,
        body="Greptile PR feedback",
        created_at="2026-12-03T12:01:00Z",
    )
    github.add_check_run(
        gr["repo_full_name"],
        head_sha=gr["head_commit"],
        name="Greptile Review",
        app_slug="greptile-apps",
        status="completed",
        conclusion="success",
        completed_at="2026-12-03T12:01:05Z",
    )

    pl = by_pid["proofline"]
    github.add_pr_review(
        pl["repo_full_name"],
        pl["pr_number"],
        user_login="proofline[bot]",
        user_id=3003,
        body="Proofline review findings",
        submitted_at="2026-12-03T12:02:00Z",
    )
    github.add_check_run(
        pl["repo_full_name"],
        head_sha=pl["head_commit"],
        name="Proofline Review",
        app_slug="proofline-ai",
        status="completed",
        conclusion="neutral",
        completed_at="2026-12-03T12:02:02Z",
    )

    # Provision an unrelated infrastructure_aware attempt in the same run to confirm context partitioning.
    with closing(initialize_database(db_path)) as conn:
        repo = BenchmarkRepository(conn)
        infra_attempt = repo.create_attempt(
            run_id="pilot-collect",
            provider_id="coderabbit",
            case_id="01",
            context_mode=ContextMode.INFRASTRUCTURE_AWARE.value,
            extra_inputs={"track": "exploratory"},
        )
        repo.claim_attempt(infra_attempt.attempt_id, worker_id="infra-worker")
        BenchmarkProvisioner(conn, github).provision_attempt(
            infra_attempt.attempt_id,
            owner="test-owner",
            context_mode=ContextMode.INFRASTRUCTURE_AWARE,
            infrastructure_note="exploratory context isolation test",
        )

    assert (
        pilot_main(
            [
                "collect-export",
                "--db",
                str(db_path),
                "--run-id",
                "pilot-collect",
                "--settling-seconds",
                "0",
                "--timeout-seconds",
                "60",
                "--poll-interval-seconds",
                "0",
                "--max-polls",
                "5",
                "--export-output",
                str(export_path),
            ],
            github_factory=lambda: github,
        )
        == 0
    )
    collect_summary = json.loads(capsys.readouterr().out)
    assert len(collect_summary["collected"]) == 3
    for item in collect_summary["collected"]:
        assert item["collection_status"] == "captured"
        assert item["first_response_artifact_id"] is not None

    exported = json.loads(export_path.read_text(encoding="utf-8"))
    assert exported["schema"] == "benchmark-review-export-v1"
    assert exported["filtered_context_mode"] == ContextMode.CODE_ONLY.value
    assert exported["cross_provider_datasets"]["shared_evidence"] == []
    assert exported["isolated_exploratory_tracks"]["infrastructure_aware"] == []

    code_only_entries = exported["cross_provider_datasets"]["code_only"]
    assert len(code_only_entries) == 3
    exported_by_pid = {entry["provider_id"]: entry for entry in code_only_entries}
    assert set(exported_by_pid) == {"coderabbit", "greptile", "proofline"}

    for pid, entry in exported_by_pid.items():
        assert entry["attempt_status"] == AttemptStatus.COMPLETED.value
        assert entry["context_mode"] == ContextMode.CODE_ONLY.value
        assert entry["collection_status"] == "captured"
        assert entry["first_response_artifact"] is not None
        assert entry["first_response_bundle"] is not None
        matched = [o for o in entry["observations"] if o["matched_provider_id"] == pid]
        assert len(matched) >= 2
        assert all(
            o["identity_classification"]
            in {IdentityClassification.PROVIDER_BOT.value, IdentityClassification.PROVIDER_APP.value}
            for o in matched
        )

    cr_non_provider = [
        o for o in exported_by_pid["coderabbit"]["observations"] if o["matched_provider_id"] is None
    ]
    assert len(cr_non_provider) == 1
    assert cr_non_provider[0]["identity_classification"] == IdentityClassification.HUMAN.value
    assert cr_non_provider[0]["author_login"] == "random-bystander"

    with closing(initialize_database(db_path)) as conn:
        full_export = export_run_results(conn, run_id="pilot-collect", context_mode=None)
        assert len(full_export["cross_provider_datasets"]["code_only"]) == 3
        assert len(full_export["isolated_exploratory_tracks"]["infrastructure_aware"]) == 1

    # Also verify resuming provision after COMPLETED does not fail, and benchmark.cli CLI export parses.
    assert (
        pilot_main(
            _provision_common_args(db_path, cfg_path, run_id="pilot-collect"),
            github_factory=lambda: github,
        )
        == 0
    )
    post_complete_prov = json.loads(capsys.readouterr().out)
    assert all(item["status"] == "completed" for item in post_complete_prov["attempts"])

    cli_export_path = tmp_path / "cli_export.json"
    assert (
        benchmark_cli_main(
            [
                "--db",
                str(db_path),
                "export",
                "--run-id",
                "pilot-collect",
                "--context-mode",
                "code_only",
                "--output",
                str(cli_export_path),
            ]
        )
        == 0
    )
    assert json.loads(cli_export_path.read_text(encoding="utf-8")) == exported


def test_pilot_credential_safety(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)
    fake_secret = "ghp_PilotSecretTokenValue987654321XYZ"
    monkeypatch.setenv("GITHUB_TOKEN", fake_secret)
    monkeypatch.delenv("GH_TOKEN", raising=False)

    # 1. Secret-like key in provider-config is rejected upfront.
    bad_cfg = _write_provider_config(
        tmp_path, {"coderabbit": {"github_token": fake_secret}}
    )
    assert (
        pilot_main(
            _provision_common_args(tmp_path / "bad.sqlite", bad_cfg),
            github_factory=lambda: FakeGitHubClient(default_owner="test-owner"),
        )
        == 1
    )
    bad_err = capsys.readouterr().err
    assert fake_secret not in bad_err

    # 2. Failure carrying an authorization token is sanitized across logs, stdout, stderr, DB, and export.
    db_path = tmp_path / "cred.sqlite"
    good_cfg = _write_provider_config(tmp_path)
    export_path = tmp_path / "cred_export.json"
    github = _TransientRepoFailureGitHub(
        fail_provider_token="greptile",
        secret_to_embed=fake_secret,
        default_owner="test-owner",
    )

    assert (
        pilot_main(
            _provision_common_args(
                db_path, good_cfg, run_id="pilot-cred", extra=["--continue-on-error"]
            ),
            github_factory=lambda: github,
        )
        == 1
    )
    captured_prov = capsys.readouterr()
    assert fake_secret not in captured_prov.out
    assert fake_secret not in captured_prov.err
    assert fake_secret not in caplog.text

    # Complete recovery + collection + export.
    assert (
        pilot_main(
            _provision_common_args(db_path, good_cfg, run_id="pilot-cred"),
            github_factory=lambda: github,
        )
        == 0
    )
    capsys.readouterr()

    with closing(initialize_database(db_path)) as conn:
        repo = BenchmarkRepository(conn)
        for att in repo.list_attempts(run_id="pilot-cred"):
            prov_repo = conn.execute(
                "SELECT full_name FROM provider_repos WHERE attempt_id = ?",
                (att.attempt_id,),
            ).fetchone()
            pr_row = conn.execute(
                "SELECT pr_number FROM provisioned_prs WHERE attempt_id = ?",
                (att.attempt_id,),
            ).fetchone()
            cfg = PROVIDER_CONFIG[att.provider_id]
            github.add_pr_review(
                prov_repo["full_name"],
                pr_row["pr_number"],
                user_login=cfg["bot_logins"][0],
                body=f"Clean finding from {att.provider_id}",
                submitted_at="2026-12-03T12:10:00Z",
            )

    assert (
        pilot_main(
            [
                "collect-export",
                "--db",
                str(db_path),
                "--run-id",
                "pilot-cred",
                "--settling-seconds",
                "0",
                "--timeout-seconds",
                "60",
                "--poll-interval-seconds",
                "0",
                "--max-polls",
                "5",
                "--export-output",
                str(export_path),
            ],
            github_factory=lambda: github,
        )
        == 0
    )
    captured_collect = capsys.readouterr()
    assert fake_secret not in captured_collect.out
    assert fake_secret not in captured_collect.err
    assert fake_secret not in caplog.text
    assert fake_secret not in export_path.read_text(encoding="utf-8")

    # Inspect every row of every table in SQLite to guarantee no secret leaked.
    with closing(sqlite3.connect(db_path)) as raw_conn:
        tables = [
            r[0]
            for r in raw_conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            ).fetchall()
        ]
        for table in tables:
            for row in raw_conn.execute(f"SELECT * FROM {table}").fetchall():
                assert fake_secret not in repr(row)

    # 3. Missing env token fails cleanly without network calls in live RestGitHubClient mode.
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    monkeypatch.delenv("GH_TOKEN", raising=False)
    assert pilot_main(_provision_common_args(tmp_path / "noenv.sqlite", good_cfg)) == 1
    noenv_err = capsys.readouterr().err
    assert "Missing GitHub token" in noenv_err
