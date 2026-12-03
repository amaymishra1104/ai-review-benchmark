"""Offline tests for Phase 3B review collection, provider matching, capture, resume, and export."""

from collections.abc import Mapping
from contextlib import closing
import json
from pathlib import Path
import shutil

import pytest

from benchmark.cases import load_case_fixture
from benchmark.cli import main as cli_main
from benchmark.collector import ReviewCollector, export_attempt_results, export_run_results
from benchmark.db import (
    DEFAULT_MIGRATIONS_DIR,
    connect,
    current_schema_version,
    initialize_database,
    migrate,
)
from benchmark.errors import ValidationError
from benchmark.github_client import FakeGitHubClient, GitHubAPIError, GitHubRateLimitError
from benchmark.identities import ProviderIdentityMatcher
from benchmark.models import (
    AttemptStatus,
    CollectionStatus,
    ContextMode,
    IdentityClassification,
    RepoLifecycleState,
    ReviewSurface,
)
from benchmark.provisioner import BenchmarkProvisioner
from benchmark.repository import BenchmarkRepository


def _setup_provisioned_attempt(
    conn,
    github: FakeGitHubClient,
    *,
    provider_id: str = "coderabbit",
    provider_name: str = "CodeRabbit",
    provider_config: dict[str, object] | None = None,
    case_id: str = "01",
    context_mode: ContextMode = ContextMode.CODE_ONLY,
    run_id: str | None = None,
):
    repo = BenchmarkRepository(conn)
    if run_id is None:
        run = repo.create_run(config={"batch": "phase3b", "mode": context_mode.value})
    else:
        run = repo.get_run(run_id)
    cfg = provider_config or {
        "app_slug": "coderabbitai",
        "bot_logins": ["coderabbitai[bot]"],
        "placeholder_phrases": ["review in progress"],
    }
    repo.register_provider(provider_id=provider_id, name=provider_name, config=cfg)
    fixture = load_case_fixture(case_id)
    repo.register_case_fixture(fixture)
    attempt = repo.create_attempt(
        run_id=run.run_id,
        provider_id=provider_id,
        case_id=case_id,
        context_mode=context_mode.value,
    )
    running_attempt = repo.claim_attempt(attempt.attempt_id, worker_id="test-worker")
    app_slug = str(cfg.get("app_slug") or "coderabbitai")
    github.granted_apps_by_default.add(app_slug)
    prov = BenchmarkProvisioner(conn, github)
    res = prov.provision_attempt(
        running_attempt.attempt_id,
        owner="test-owner",
        context_mode=context_mode,
        app_slug=app_slug,
    )
    assert res.pr is not None
    return run, running_attempt, res


def test_migration_003_upgrades_database_and_renames_provider_timestamp(tmp_path: Path) -> None:
    mig_dir = tmp_path / "migs"
    mig_dir.mkdir()
    shutil.copyfile(DEFAULT_MIGRATIONS_DIR / "001_initial.sql", mig_dir / "001_initial.sql")
    shutil.copyfile(
        DEFAULT_MIGRATIONS_DIR / "002_phase3_provisioning_collection.sql",
        mig_dir / "002_phase3_provisioning_collection.sql",
    )

    db_path = tmp_path / "upgrade_003.sqlite"
    with closing(connect(db_path)) as conn:
        assert migrate(conn, migrations_dir=mig_dir) == 2
        shutil.copyfile(
            DEFAULT_MIGRATIONS_DIR / "003_phase3b_review_collection.sql",
            mig_dir / "003_phase3b_review_collection.sql",
        )
        assert migrate(conn, migrations_dir=mig_dir) == 3
        assert current_schema_version(conn) == 3

        cols = {
            row["name"]
            for row in conn.execute("PRAGMA table_info(collection_checkpoints)").fetchall()
        }
        assert "provider_reported_completed_at" in cols
        assert "provider_completed_at" not in cols
        assert {
            "head_sha",
            "completion_detected_at",
            "settling_deadline_at",
            "settling_deadline_epoch",
            "first_response_artifact_id",
        }.issubset(cols)
        tables = {
            row[0]
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall()
        }
        assert "review_observations" in tables


def test_configurable_provider_identities_and_unknown_preservation(tmp_path: Path) -> None:
    github = FakeGitHubClient(default_owner="test-owner")
    with closing(initialize_database(tmp_path / "ids.sqlite")) as conn:
        _, attempt, prov_res = _setup_provisioned_attempt(
            conn,
            github,
            provider_id="greptile",
            provider_name="Greptile",
            provider_config={
                "app_slug": "greptile-app",
                "bot_logins": ["greptile-apps[bot]"],
                "bot_user_ids": [777],
                "check_run_names": ["Greptile Review"],
            },
        )
        full_name = prov_res.repo.full_name
        pr = prov_res.pr
        assert pr is not None

        # Unknown bot and human comments arrive before provider responds.
        github.add_issue_comment(
            full_name,
            pr.pr_number or 1,
            user_login="random-bot[bot]",
            user_id=999,
            user_type="Bot",
            body="Unconfigured dependency bot",
            created_at="2026-12-03T10:00:00Z",
        )
        github.add_issue_comment(
            full_name,
            pr.pr_number or 1,
            user_login="alice",
            user_id=101,
            user_type="User",
            body="Looks clean to me",
            created_at="2026-12-03T10:01:00Z",
        )
        github.add_check_run(
            full_name,
            head_sha=pr.head_commit,
            name="Other CI",
            status="completed",
            conclusion="success",
            app_slug="unrelated-ci",
            completed_at="2026-12-03T10:02:00Z",
        )

        collector = ReviewCollector(conn, github)
        res1 = collector.collect_once(
            attempt.attempt_id, timeout_seconds=300.0, settling_seconds=0.0
        )
        # Unknown actors must NOT mark provider completion or trigger first-response capture.
        assert res1.provider_responded is False
        assert res1.checkpoint.collection_status == CollectionStatus.AWAITING_SIGNAL
        assert res1.checkpoint.first_response_artifact_id is None
        assert res1.checkpoint.unclassified_count == 3
        assert len(res1.observations) == 3
        classifications = {obs.identity_classification for obs in res1.observations}
        assert classifications == {IdentityClassification.UNKNOWN_BOT, IdentityClassification.HUMAN}

        # Provider check run matching configured name & review matching user_id complete it.
        github.add_pr_review(
            full_name,
            pr.pr_number or 1,
            user_login="custom-greptile-login",
            user_id=777,
            user_type="Bot",
            state_value="COMMENTED",
            body="Found SQL ordering bug",
            submitted_at="2026-12-03T10:03:00Z",
        )
        github.add_check_run(
            full_name,
            head_sha=pr.head_commit,
            name="Greptile Review",
            status="completed",
            conclusion="success",
            completed_at="2026-12-03T10:04:00Z",
        )
        res2 = collector.collect_once(
            attempt.attempt_id, timeout_seconds=300.0, settling_seconds=0.0
        )
        assert res2.provider_responded is True
        assert res2.first_response_captured is True
        assert res2.checkpoint.collection_status == CollectionStatus.CAPTURED
        assert res2.checkpoint.provider_reported_completed_at == "2026-12-03T10:04:00Z"
        assert res2.checkpoint.first_response_artifact_id is not None

        # Verify invalid matcher config raises ValidationError cleanly.
        provider_bad = BenchmarkRepository(conn).register_provider(
            provider_id="bad", name="Bad", config={"bot_logins": "not-a-list"}
        )
        with pytest.raises(ValidationError, match="bot_logins"):
            ProviderIdentityMatcher.from_provider(provider_bad)


def test_collector_deduplication_edit_revisions_and_first_response_immutability(
    tmp_path: Path,
) -> None:
    now = 5_000_000.0
    github = FakeGitHubClient(default_owner="test-owner")

    with closing(initialize_database(tmp_path / "edits.sqlite")) as conn:
        _, attempt, prov_res = _setup_provisioned_attempt(
            conn,
            github,
            provider_id="coderabbit",
            provider_config={
                "app_slug": "coderabbitai",
                "bot_logins": ["coderabbitai[bot]"],
                "placeholder_phrases": ["review in progress", "summarizing"],
            },
        )
        full_name = prov_res.repo.full_name
        pr = prov_res.pr
        assert pr is not None and pr.pr_number is not None

        # 1. Placeholder comment arrives; response started but NOT yet complete.
        summary_comment = github.add_issue_comment(
            full_name,
            pr.pr_number,
            user_login="coderabbitai[bot]",
            body="Walkthrough: review in progress...",
            created_at="2026-12-03T11:00:00Z",
        )
        collector = ReviewCollector(conn, github, clock_fn=lambda: now, sleep_fn=lambda _: None)
        r1 = collector.collect_once(attempt.attempt_id, settling_seconds=0.0)
        assert r1.provider_responded is True
        assert r1.first_response_captured is False
        assert r1.checkpoint.collection_status == CollectionStatus.SETTLING
        assert r1.checkpoint.first_response_artifact_id is None

        # 2. Polling again with unchanged remote payload creates zero duplicate observations.
        now += 10.0
        r_dup = collector.collect_once(attempt.attempt_id, settling_seconds=0.0)
        assert r_dup.new_observation_count == 0
        assert r_dup.updated_observation_count == 0
        assert len(r_dup.observations) == 1

        # 3. Comment is edited with final review + inline comment arrives -> captures first response!
        github.update_issue_comment(
            full_name,
            pr.pr_number,
            summary_comment.comment_id,
            body="Final walkthrough: found lexicographic migration sorting bug.",
            updated_at="2026-12-03T11:00:45Z",
        )
        inline = github.add_review_comment(
            full_name,
            pr.pr_number,
            user_login="coderabbitai[bot]",
            body="Use numeric key sorting here.",
            path="reports.py",
            line=34,
            created_at="2026-12-03T11:00:46Z",
        )
        now += 15.0
        r2 = collector.collect_once(attempt.attempt_id, settling_seconds=0.0)
        assert r2.new_observation_count == 1
        assert r2.updated_observation_count == 1
        assert r2.first_response_captured is True
        assert r2.checkpoint.collection_status == CollectionStatus.CAPTURED
        assert r2.checkpoint.completion_detected_at is not None
        # Comment-only provider without check_run/pr_review submitted_at leaves provider_reported_completed_at NULL.
        assert r2.checkpoint.provider_reported_completed_at is None
        frozen_artifact_id = r2.checkpoint.first_response_artifact_id
        assert frozen_artifact_id is not None

        repo = BenchmarkRepository(conn)
        frozen_artifact = repo.get_artifact(frozen_artifact_id)
        frozen_sha = frozen_artifact.payload_sha256

        # 4. Subsequent post-cutoff edits remain preserved as revision 2/3 without altering first-response artifact.
        github.update_review_comment(
            full_name,
            pr.pr_number,
            inline.comment_id,
            body="Updated suggestion: use Path sort key.",
            updated_at="2026-12-03T11:02:00Z",
        )
        now += 30.0
        r3 = collector.collect_once(attempt.attempt_id, settling_seconds=0.0)
        assert r3.first_response_captured is False
        assert r3.updated_observation_count == 1
        assert r3.checkpoint.first_response_artifact_id == frozen_artifact_id
        assert repo.get_artifact(frozen_artifact_id).payload_sha256 == frozen_sha

        revisions = [
            (obs.surface, obs.external_id, obs.revision, obs.is_update, obs.is_after_first_response)
            for obs in r3.observations
        ]
        assert (ReviewSurface.ISSUE_COMMENT, str(summary_comment.comment_id), 2, True, False) in revisions
        assert (ReviewSurface.REVIEW_COMMENT, str(inline.comment_id), 2, True, True) in revisions
        assert repo.get_attempt(attempt.attempt_id).status == AttemptStatus.RUNNING
        assert prov_res.repo is not None
        assert BenchmarkProvisioner(conn, github).get_repo_for_attempt(attempt.attempt_id).lifecycle_state == RepoLifecycleState.COLLECTED


def test_collector_timeout_interruption_retry_and_rate_limit_recovery(tmp_path: Path) -> None:
    now = 6_000_000.0

    def clock() -> float:
        return now

    def fake_sleep(seconds: float) -> None:
        nonlocal now
        now += seconds

    class _FlakyGitHubClient(FakeGitHubClient):
        def __init__(self, **kwargs: object) -> None:
            super().__init__(**kwargs)  # type: ignore[arg-type]
            self.fail_next_issue_polls = 0

        def list_issue_comments(self, full_name: str, pr_number: int):
            if self.fail_next_issue_polls > 0:
                self.fail_next_issue_polls -= 1
                raise GitHubRateLimitError(
                    "Rate limited",
                    status_code=429,
                    retryable=True,
                    retry_after_seconds=2.0,
                )
            return super().list_issue_comments(full_name, pr_number)

    # Case 1: Interruption/transient rate limits recover safely without duplicating observations.
    github = _FlakyGitHubClient(default_owner="test-owner")
    with closing(initialize_database(tmp_path / "retry.sqlite")) as conn:
        _, attempt, prov_res = _setup_provisioned_attempt(
            conn,
            github,
            provider_id="proofline",
            provider_name="Proofline",
            provider_config={"app_slug": "proofline-app", "bot_logins": ["proofline[bot]"]},
        )
        full_name = prov_res.repo.full_name
        pr = prov_res.pr
        assert pr is not None and pr.pr_number is not None

        github.add_check_run(
            full_name,
            head_sha=pr.head_commit,
            name="Proofline Review",
            status="in_progress",
            app_slug="proofline-app",
            started_at="2026-12-03T12:00:00Z",
        )
        collector = ReviewCollector(conn, github, clock_fn=clock, sleep_fn=fake_sleep)
        r_init = collector.collect_once(attempt.attempt_id, timeout_seconds=100.0)
        assert r_init.checkpoint.collection_status == CollectionStatus.SETTLING

        # Simulate interrupted poll due to rate limit; checkpoint preserves last error cleanly.
        github.fail_next_issue_polls = 1
        with pytest.raises(GitHubRateLimitError):
            collector.collect_once(attempt.attempt_id, timeout_seconds=100.0)
        cp_err = collector.get_checkpoint(attempt.attempt_id)
        assert cp_err is not None and cp_err.last_error_category == "GitHubRateLimitError"
        assert cp_err.collection_status == CollectionStatus.SETTLING

        # Complete check run and retry with transient 429 handled by collect_until_complete.
        check_id = cp_err.check_run_id
        assert check_id is not None
        github.update_check_run(
            full_name,
            check_id,
            status="completed",
            conclusion="success",
            completed_at="2026-12-03T12:01:00Z",
        )
        github.add_pr_review(
            full_name,
            pr.pr_number,
            user_login="proofline[bot]",
            body="Found defect",
            submitted_at="2026-12-03T12:01:00Z",
        )
        github.fail_next_issue_polls = 1
        r_final = collector.collect_until_complete(
            attempt.attempt_id,
            timeout_seconds=100.0,
            settling_seconds=0.0,
            poll_interval_seconds=1.0,
            max_polls=4,
            finalize_attempt=True,
        )
        assert r_final.checkpoint.collection_status == CollectionStatus.CAPTURED
        assert r_final.checkpoint.last_error_category is None
        assert BenchmarkRepository(conn).get_attempt(attempt.attempt_id).status == AttemptStatus.COMPLETED

    # Case 2: Timeout preserves partial observations cleanly without setting first_response_artifact_id.
    github2 = FakeGitHubClient(default_owner="test-owner")
    with closing(initialize_database(tmp_path / "timeout.sqlite")) as conn2:
        _, attempt2, prov_res2 = _setup_provisioned_attempt(
            conn2,
            github2,
            provider_id="coderabbit",
            provider_config={"app_slug": "coderabbitai", "bot_logins": ["coderabbitai[bot]"]},
        )
        github2.add_check_run(
            prov_res2.repo.full_name,
            head_sha=prov_res2.pr.head_commit,  # type: ignore[union-attr]
            name="CodeRabbit",
            status="queued",
            app_slug="coderabbitai",
            started_at="2026-12-03T12:00:00Z",
        )
        collector2 = ReviewCollector(conn2, github2, clock_fn=clock, sleep_fn=fake_sleep)
        r_to = collector2.collect_until_complete(
            attempt2.attempt_id,
            timeout_seconds=10.0,
            settling_seconds=0.0,
            poll_interval_seconds=6.0,
            finalize_attempt=True,
        )
        assert r_to.checkpoint.collection_status == CollectionStatus.TIMED_OUT
        assert r_to.checkpoint.first_response_artifact_id is None
        assert len(r_to.observations) == 1
        assert BenchmarkRepository(conn2).get_attempt(attempt2.attempt_id).status == AttemptStatus.TIMED_OUT


def test_deterministic_export_and_cli_collect_and_export_preserve_context_isolation(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    db_path = tmp_path / "export.sqlite"
    github = FakeGitHubClient(default_owner="test-owner")

    with closing(initialize_database(db_path)) as conn:
        repo = BenchmarkRepository(conn)
        run = repo.create_run(config={"batch": "multi-context"})

        _, att_code, res_code = _setup_provisioned_attempt(
            conn,
            github,
            provider_id="coderabbit",
            case_id="04",
            context_mode=ContextMode.CODE_ONLY,
            run_id=run.run_id,
        )
        _, att_shared, res_shared = _setup_provisioned_attempt(
            conn,
            github,
            provider_id="greptile",
            provider_name="Greptile",
            provider_config={"app_slug": "greptile-bot", "bot_logins": ["greptile[bot]"]},
            case_id="04",
            context_mode=ContextMode.SHARED_EVIDENCE,
            run_id=run.run_id,
        )
        _, att_infra, res_infra = _setup_provisioned_attempt(
            conn,
            github,
            provider_id="proofline",
            provider_name="Proofline",
            provider_config={"app_slug": "proofline-bot", "bot_logins": ["proofline[bot]"]},
            case_id="04",
            context_mode=ContextMode.INFRASTRUCTURE_AWARE,
            run_id=run.run_id,
        )

        github.add_pr_review(
            res_code.repo.full_name,
            res_code.pr.pr_number or 1,  # type: ignore[union-attr]
            user_login="coderabbitai[bot]",
            body="Code-only observation",
            submitted_at="2026-12-03T13:00:00Z",
        )
        github.add_issue_comment(
            res_shared.repo.full_name,
            res_shared.pr.pr_number or 1,  # type: ignore[union-attr]
            user_login="greptile[bot]",
            body="Shared-evidence observation",
            created_at="2026-12-03T13:01:00Z",
        )
        github.add_issue_comment(
            res_infra.repo.full_name,
            res_infra.pr.pr_number or 1,  # type: ignore[union-attr]
            user_login="proofline[bot]",
            body="Infra-aware exploratory observation",
            created_at="2026-12-03T13:02:00Z",
        )

    # Collect via CLI command with offline github_factory.
    for aid in (att_code.attempt_id, att_shared.attempt_id, att_infra.attempt_id):
        rc = cli_main(
            [
                "--db",
                str(db_path),
                "collect",
                aid,
                "--settling-seconds",
                "0",
                "--max-polls",
                "1",
                "--finalize-attempt",
            ],
            github_factory=lambda: github,
        )
        assert rc == 0
        out = json.loads(capsys.readouterr().out)
        assert out["collection_status"] == "captured"

    out_path = tmp_path / "run_export.json"
    rc_exp = cli_main(
        ["--db", str(db_path), "export", "--run-id", run.run_id, "--output", str(out_path)]
    )
    assert rc_exp == 0
    exported = json.loads(out_path.read_text(encoding="utf-8"))

    # Datasets stay strictly separated across code_only, shared_evidence, and infrastructure_aware.
    code_only = exported["cross_provider_datasets"]["code_only"]
    shared = exported["cross_provider_datasets"]["shared_evidence"]
    infra = exported["isolated_exploratory_tracks"]["infrastructure_aware"]
    assert [item["attempt_id"] for item in code_only] == [att_code.attempt_id]
    assert [item["attempt_id"] for item in shared] == [att_shared.attempt_id]
    assert [item["attempt_id"] for item in infra] == [att_infra.attempt_id]
    assert code_only[0]["pr"]["head_commit"] == res_code.pr.head_commit  # type: ignore[union-attr]
    assert code_only[0]["surfaces_present"] == ["pr_review"]
    assert code_only[0]["first_response_bundle"]["schema"] == "first-response-bundle-v1"

    # Filtered export omits other context modes and matches repeated invocations byte-for-byte.
    with closing(connect(db_path)) as conn:
        filtered_shared = export_run_results(
            conn, run_id=run.run_id, context_mode=ContextMode.SHARED_EVIDENCE
        )
        assert filtered_shared["cross_provider_datasets"]["code_only"] == []
        assert len(filtered_shared["cross_provider_datasets"]["shared_evidence"]) == 1
        assert filtered_shared["isolated_exploratory_tracks"]["infrastructure_aware"] == []
        assert export_attempt_results(conn, att_code.attempt_id) == export_attempt_results(
            conn, att_code.attempt_id
        )


def test_settling_default_30s_no_new_observations_and_cli_default(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    now = 7_000_000.0

    def clock() -> float:
        return now

    def fake_sleep(seconds: float) -> None:
        nonlocal now
        now += seconds

    db_path = tmp_path / "settle_default.sqlite"
    github = FakeGitHubClient(default_owner="test-owner")

    with closing(initialize_database(db_path)) as conn:
        _, attempt, prov_res = _setup_provisioned_attempt(
            conn,
            github,
            provider_id="coderabbit",
            provider_config={"app_slug": "coderabbitai", "bot_logins": ["coderabbitai[bot]"]},
        )
        full_name = prov_res.repo.full_name
        pr = prov_res.pr
        assert pr is not None and pr.pr_number is not None

        github.add_check_run(
            full_name,
            head_sha=pr.head_commit,
            name="CodeRabbit",
            status="completed",
            conclusion="success",
            app_slug="coderabbitai",
            completed_at="2026-12-03T14:00:00Z",
        )
        github.add_pr_review(
            full_name,
            pr.pr_number,
            user_login="coderabbitai[bot]",
            body="Initial review",
            submitted_at="2026-12-03T14:00:00Z",
        )

        # CLI defaults to 30s settling, so --max-polls 1 pauses in SETTLING with deadline recorded.
        rc = cli_main(
            ["--db", str(db_path), "collect", attempt.attempt_id, "--max-polls", "1"],
            github_factory=lambda: github,
        )
        assert rc == 0
        cli_out = json.loads(capsys.readouterr().out)
        assert cli_out["collection_status"] == "settling"
        assert cli_out["first_response_captured"] is False
        assert cli_out["first_response_artifact_id"] is None
        assert cli_out["settling_deadline_at"] is not None

        # Finish settling via deterministic clock using default 30s settling and no new events.
        cp = ReviewCollector(conn, github).get_checkpoint(attempt.attempt_id)
        assert cp is not None and cp.settling_deadline_epoch is not None
        now = cp.settling_deadline_epoch - 10.0

        collector = ReviewCollector(conn, github, clock_fn=clock, sleep_fn=fake_sleep)
        r_mid = collector.collect_once(attempt.attempt_id)
        assert r_mid.checkpoint.collection_status == CollectionStatus.SETTLING
        assert r_mid.first_response_captured is False

        r_done = collector.collect_until_complete(
            attempt.attempt_id,
            poll_interval_seconds=5.0,
            finalize_attempt=True,
        )
        assert r_done.first_response_captured is True
        assert r_done.checkpoint.collection_status == CollectionStatus.CAPTURED
        assert r_done.checkpoint.first_response_artifact_id is not None
        assert now == pytest.approx(cp.settling_deadline_epoch)

        # Subsequent post-cutoff comment is preserved separately without modifying first-response artifact.
        github.add_issue_comment(
            full_name,
            pr.pr_number,
            user_login="coderabbitai[bot]",
            body="Late follow-up note",
            created_at="2026-12-03T14:05:00Z",
        )
        now += 60.0
        r_late = collector.collect_once(attempt.attempt_id)
        assert r_late.first_response_captured is False
        assert any(obs.is_after_first_response for obs in r_late.observations)
        assert (
            r_late.checkpoint.first_response_artifact_id
            == r_done.checkpoint.first_response_artifact_id
        )


def test_settling_resets_on_new_observations_and_edited_comments(tmp_path: Path) -> None:
    now = 8_000_000.0
    github = FakeGitHubClient(default_owner="test-owner")

    with closing(initialize_database(tmp_path / "settle_reset.sqlite")) as conn:
        _, attempt, prov_res = _setup_provisioned_attempt(
            conn,
            github,
            provider_id="coderabbit",
            provider_config={"app_slug": "coderabbitai", "bot_logins": ["coderabbitai[bot]"]},
        )
        full_name = prov_res.repo.full_name
        pr = prov_res.pr
        assert pr is not None and pr.pr_number is not None

        summary = github.add_issue_comment(
            full_name,
            pr.pr_number,
            user_login="coderabbitai[bot]",
            body="Initial summary",
            created_at="2026-12-03T15:00:00Z",
        )
        collector = ReviewCollector(conn, github, clock_fn=lambda: now, sleep_fn=lambda _: None)

        # t=0: Start 30s settling -> deadline = 30.
        r0 = collector.collect_once(attempt.attempt_id, settling_seconds=30.0)
        assert r0.checkpoint.collection_status == CollectionStatus.SETTLING
        assert r0.checkpoint.settling_deadline_epoch == pytest.approx(8_000_030.0)

        # t=12: New inline comment arrives -> resets deadline to 12 + 30 = 42.
        now = 8_000_012.0
        github.add_review_comment(
            full_name,
            pr.pr_number,
            user_login="coderabbitai[bot]",
            body="Inline finding #1",
            path="reports.py",
            line=10,
            created_at="2026-12-03T15:00:12Z",
        )
        r1 = collector.collect_once(attempt.attempt_id, settling_seconds=30.0)
        assert r1.checkpoint.collection_status == CollectionStatus.SETTLING
        assert r1.checkpoint.settling_deadline_epoch == pytest.approx(8_000_042.0)

        # t=25: Existing summary comment edited -> resets deadline to 25 + 30 = 55.
        now = 8_000_025.0
        github.update_issue_comment(
            full_name,
            pr.pr_number,
            summary.comment_id,
            body="Initial summary + edited section",
            updated_at="2026-12-03T15:00:25Z",
        )
        r2 = collector.collect_once(attempt.attempt_id, settling_seconds=30.0)
        assert r2.updated_observation_count == 1
        assert r2.checkpoint.collection_status == CollectionStatus.SETTLING
        assert r2.checkpoint.settling_deadline_epoch == pytest.approx(8_000_055.0)

        # t=45 (< 55): Original and first-reset deadlines passed, still settling!
        now = 8_000_045.0
        r3 = collector.collect_once(attempt.attempt_id, settling_seconds=30.0)
        assert r3.checkpoint.collection_status == CollectionStatus.SETTLING
        assert r3.checkpoint.first_response_artifact_id is None

        # t=55: Timer expires with clean sweep -> freezes artifact containing all revisions.
        now = 8_000_055.0
        r4 = collector.collect_once(attempt.attempt_id, settling_seconds=30.0)
        assert r4.first_response_captured is True
        assert r4.checkpoint.collection_status == CollectionStatus.CAPTURED
        assert r4.checkpoint.first_response_artifact_id is not None
        bundle = json.loads(
            BenchmarkRepository(conn)
            .get_artifact(r4.checkpoint.first_response_artifact_id)
            .payload_text
        )
        assert len(bundle["observations"]) == 3


def test_settling_final_sweep_captures_near_deadline_observations(tmp_path: Path) -> None:
    now = 9_000_000.0

    def clock() -> float:
        return now

    def fake_sleep(seconds: float) -> None:
        nonlocal now
        now += seconds
        # Simulate a late-arriving inline finding posted at t=29s right before final sweep at t=30s.
        if now >= 9_000_029.0 and not posted_near_deadline["done"]:
            posted_near_deadline["done"] = True
            github.add_review_comment(
                full_name,
                pr_number,
                user_login="coderabbitai[bot]",
                body="Near-deadline inline finding",
                path="console.py",
                line=8,
                created_at="2026-12-03T16:00:29Z",
            )

    posted_near_deadline = {"done": False}
    github = FakeGitHubClient(default_owner="test-owner")

    with closing(initialize_database(tmp_path / "settle_deadline.sqlite")) as conn:
        _, attempt, prov_res = _setup_provisioned_attempt(
            conn,
            github,
            provider_id="coderabbit",
            provider_config={"app_slug": "coderabbitai", "bot_logins": ["coderabbitai[bot]"]},
        )
        full_name = prov_res.repo.full_name
        assert prov_res.pr is not None and prov_res.pr.pr_number is not None
        pr_number = prov_res.pr.pr_number

        github.add_pr_review(
            full_name,
            pr_number,
            user_login="coderabbitai[bot]",
            body="Top-level review",
            submitted_at="2026-12-03T16:00:00Z",
        )
        collector = ReviewCollector(conn, github, clock_fn=clock, sleep_fn=fake_sleep)
        res = collector.collect_until_complete(
            attempt.attempt_id,
            timeout_seconds=120.0,
            settling_seconds=30.0,
            poll_interval_seconds=30.0,
            finalize_attempt=True,
        )
        assert res.checkpoint.collection_status == CollectionStatus.CAPTURED
        assert res.checkpoint.first_response_artifact_id is not None
        bundle = json.loads(
            BenchmarkRepository(conn)
            .get_artifact(res.checkpoint.first_response_artifact_id)
            .payload_text
        )
        bodies = {obs["raw_payload"]["body"] for obs in bundle["observations"]}
        assert "Near-deadline inline finding" in bodies


def test_settling_hard_timeout_and_failed_final_sweep_atomicity(tmp_path: Path) -> None:
    now = 10_000_000.0

    def clock() -> float:
        return now

    def fake_sleep(seconds: float) -> None:
        nonlocal now
        now += seconds

    # Case A: Hard timeout during settling does not freeze an incomplete first-response artifact.
    github_to = FakeGitHubClient(default_owner="test-owner")
    with closing(initialize_database(tmp_path / "settle_timeout.sqlite")) as conn_to:
        _, att_to, res_to = _setup_provisioned_attempt(
            conn_to,
            github_to,
            provider_id="coderabbit",
            provider_config={"app_slug": "coderabbitai", "bot_logins": ["coderabbitai[bot]"]},
        )
        github_to.add_pr_review(
            res_to.repo.full_name,
            res_to.pr.pr_number or 1,  # type: ignore[union-attr]
            user_login="coderabbitai[bot]",
            body="Review finished right before long settling",
            submitted_at="2026-12-03T17:00:00Z",
        )
        collector_to = ReviewCollector(conn_to, github_to, clock_fn=clock, sleep_fn=fake_sleep)
        r_to = collector_to.collect_until_complete(
            att_to.attempt_id,
            timeout_seconds=15.0,
            settling_seconds=30.0,
            poll_interval_seconds=10.0,
            finalize_attempt=True,
        )
        assert r_to.checkpoint.collection_status == CollectionStatus.TIMED_OUT
        assert r_to.checkpoint.first_response_artifact_id is None
        assert BenchmarkRepository(conn_to).list_artifacts(att_to.attempt_id) == []
        assert BenchmarkRepository(conn_to).get_attempt(att_to.attempt_id).status == AttemptStatus.TIMED_OUT

    # Case B: Failed final sweep at deadline freezes nothing; subsequent retry freezes atomically.
    class _FailingFinalSweepClient(FakeGitHubClient):
        def __init__(self, **kwargs: object) -> None:
            super().__init__(**kwargs)  # type: ignore[arg-type]
            self.fail_check_runs_once = False

        def list_check_runs_for_ref(self, full_name: str, ref: str):
            if self.fail_check_runs_once:
                self.fail_check_runs_once = False
                raise GitHubAPIError("Transient 500 during final sweep", status_code=500, retryable=True)
            return super().list_check_runs_for_ref(full_name, ref)

    now = 11_000_000.0
    github_fail = _FailingFinalSweepClient(default_owner="test-owner")
    with closing(initialize_database(tmp_path / "settle_fail.sqlite")) as conn_fail:
        _, att_fail, res_fail = _setup_provisioned_attempt(
            conn_fail,
            github_fail,
            provider_id="coderabbit",
            provider_config={"app_slug": "coderabbitai", "bot_logins": ["coderabbitai[bot]"]},
        )
        github_fail.add_pr_review(
            res_fail.repo.full_name,
            res_fail.pr.pr_number or 1,  # type: ignore[union-attr]
            user_login="coderabbitai[bot]",
            body="Ready for settling",
            submitted_at="2026-12-03T18:00:00Z",
        )
        collector_fail = ReviewCollector(conn_fail, github_fail, clock_fn=clock, sleep_fn=fake_sleep)
        r_start = collector_fail.collect_once(
            att_fail.attempt_id, timeout_seconds=120.0, settling_seconds=30.0
        )
        assert r_start.checkpoint.collection_status == CollectionStatus.SETTLING

        # Advance past settling deadline, fail final sweep -> no artifact persisted, checkpoint remains SETTLING.
        now = 11_000_030.0
        github_fail.fail_check_runs_once = True
        with pytest.raises(GitHubAPIError, match="Transient 500"):
            collector_fail.collect_once(
                att_fail.attempt_id, timeout_seconds=120.0, settling_seconds=30.0
            )
        repo_fail = BenchmarkRepository(conn_fail)
        cp_after_err = collector_fail.get_checkpoint(att_fail.attempt_id)
        assert cp_after_err is not None
        assert cp_after_err.collection_status == CollectionStatus.SETTLING
        assert cp_after_err.first_response_artifact_id is None
        assert repo_fail.list_artifacts(att_fail.attempt_id) == []

        # Retry final sweep -> succeeds atomically; repeated sweep is idempotent (still 1 artifact).
        now = 11_000_031.0
        r_ok = collector_fail.collect_once(
            att_fail.attempt_id, timeout_seconds=120.0, settling_seconds=30.0
        )
        assert r_ok.first_response_captured is True
        assert r_ok.checkpoint.collection_status == CollectionStatus.CAPTURED
        assert len(repo_fail.list_artifacts(att_fail.attempt_id)) == 1
        r_again = collector_fail.collect_once(
            att_fail.attempt_id, timeout_seconds=120.0, settling_seconds=30.0
        )
        assert r_again.first_response_captured is False
        assert len(repo_fail.list_artifacts(att_fail.attempt_id)) == 1


def test_collector_persists_check_run_with_secret_scanning_alerts_app_permission(
    tmp_path: Path,
) -> None:
    github = FakeGitHubClient(default_owner="test-owner")
    with closing(initialize_database(tmp_path / "perm.sqlite")) as conn:
        _, attempt, prov_res = _setup_provisioned_attempt(
            conn,
            github,
            provider_id="greptile",
            provider_name="Greptile",
            provider_config={
                "app_slug": "greptile-apps",
                "bot_logins": ["greptile-apps[bot]"],
                "bot_user_ids": [165735046],
                "check_run_names": ["Greptile Review"],
            },
        )
        assert prov_res.pr is not None

        # Inject a raw check-run payload matching GitHub's live app.permissions schema.
        github.repos[prov_res.repo.full_name].check_runs.append(
            {
                "id": 144412245714,
                "name": "Greptile Review",
                "status": "completed",
                "conclusion": "success",
                "head_sha": prov_res.pr.head_commit,
                "started_at": "2026-12-03T15:00:00Z",
                "completed_at": "2026-12-03T15:01:00Z",
                "html_url": f"https://github.com/{prov_res.repo.full_name}/runs/144412245714",
                "app": {
                    "id": 867647,
                    "slug": "greptile-apps",
                    "permissions": {
                        "checks": "write",
                        "contents": "write",
                        "pull_requests": "write",
                        "secret_scanning_alerts": "read",
                        "security_events": "read",
                        "vulnerability_alerts": "read",
                    },
                },
            }
        )

        collector = ReviewCollector(conn, github)
        res = collector.collect_once(
            attempt.attempt_id,
            timeout_seconds=120.0,
            settling_seconds=0.0,
        )
        assert res.first_response_captured is True
        assert res.checkpoint.collection_status == CollectionStatus.CAPTURED
        assert res.checkpoint.check_run_id == 144412245714
        assert res.observations[0].app_slug == "greptile-apps"
        assert res.observations[0].matched_provider_id == "greptile"
        assert res.observations[0].identity_classification == IdentityClassification.PROVIDER_APP

        # Nested secret inside raw check-run payload must still be rejected.
        github.repos[prov_res.repo.full_name].check_runs.append(
            {
                "id": 144412245715,
                "name": "Greptile Review",
                "status": "completed",
                "conclusion": "success",
                "head_sha": prov_res.pr.head_commit,
                "html_url": f"https://github.com/{prov_res.repo.full_name}/runs/144412245715",
                "app": {
                    "id": 867647,
                    "slug": "greptile-apps",
                    "client_secret": "do-not-persist",
                    "permissions": {"secret_scanning_alerts": "read"},
                },
            }
        )
        with pytest.raises(ValidationError, match="client_secret"):
            collector.collect_once(
                attempt.attempt_id,
                timeout_seconds=120.0,
                settling_seconds=0.0,
            )


def test_export_filtering_excludes_timed_out_and_unselected_providers_with_disclosure(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "filter_export.sqlite"
    github = FakeGitHubClient(default_owner="test-owner")
    now = 20_000_000.0

    with closing(initialize_database(db_path)) as conn:
        repo = BenchmarkRepository(conn)
        run = repo.create_run(config={"batch": "partial-pilot"})

        _, att_cr, res_cr = _setup_provisioned_attempt(
            conn,
            github,
            provider_id="coderabbit",
            provider_name="CodeRabbit",
            provider_config={"app_slug": "coderabbitai", "bot_logins": ["coderabbitai[bot]"]},
            case_id="01",
            context_mode=ContextMode.CODE_ONLY,
            run_id=run.run_id,
        )
        _, att_gr, _ = _setup_provisioned_attempt(
            conn,
            github,
            provider_id="greptile",
            provider_name="Greptile",
            provider_config={"app_slug": "greptile-apps", "bot_logins": ["greptile-apps[bot]"]},
            case_id="01",
            context_mode=ContextMode.CODE_ONLY,
            run_id=run.run_id,
        )
        _, att_pl, res_pl = _setup_provisioned_attempt(
            conn,
            github,
            provider_id="proofline",
            provider_name="Proofline",
            provider_config={"app_slug": "prooflinedev", "bot_logins": ["prooflinedev[bot]"]},
            case_id="01",
            context_mode=ContextMode.CODE_ONLY,
            run_id=run.run_id,
        )

        github.add_pr_review(
            res_cr.repo.full_name,
            res_cr.pr.pr_number or 1,  # type: ignore[union-attr]
            user_login="coderabbitai[bot]",
            body="CodeRabbit finding",
            submitted_at="2026-12-03T15:00:00Z",
        )
        github.add_pr_review(
            res_pl.repo.full_name,
            res_pl.pr.pr_number or 1,  # type: ignore[union-attr]
            user_login="prooflinedev[bot]",
            body="Proofline finding",
            submitted_at="2026-12-03T15:01:00Z",
        )

        collector = ReviewCollector(conn, github, clock_fn=lambda: now)
        for aid in (att_cr.attempt_id, att_pl.attempt_id):
            collector.collect_until_complete(
                aid, timeout_seconds=600.0, settling_seconds=0.0, max_polls=1, finalize_attempt=True
            )

        # Greptile times out without output.
        collector.collect_once(att_gr.attempt_id, timeout_seconds=600.0, settling_seconds=0.0)
        now += 601.0
        collector.collect_until_complete(
            att_gr.attempt_id, timeout_seconds=600.0, settling_seconds=0.0, max_polls=1, finalize_attempt=True
        )

    out_path = tmp_path / "two_providers.json"
    rc = cli_main(
        [
            "--db",
            str(db_path),
            "export",
            "--run-id",
            run.run_id,
            "--context-mode",
            "code_only",
            "--provider",
            "coderabbit",
            "--provider",
            "proofline",
            "--exclude-status",
            "timed_out",
            "--output",
            str(out_path),
        ]
    )
    assert rc == 0
    exported = json.loads(out_path.read_text(encoding="utf-8"))
    assert [e["provider_id"] for e in exported["cross_provider_datasets"]["code_only"]] == [
        "coderabbit",
        "proofline",
    ]
    assert exported["export_filters"]["is_partial_provider_comparison"] is True
    assert exported["export_filters"]["included_provider_count"] == 2
    assert len(exported["export_filters"]["excluded_attempts"]) == 1
    assert exported["export_filters"]["excluded_attempts"][0]["attempt_id"] == att_gr.attempt_id
    assert exported["export_filters"]["excluded_attempts"][0]["attempt_status"] == "timed_out"

    # Unfiltered export preserves backward-compatible structure without export_filters.
    with closing(connect(db_path)) as conn:
        unfiltered = export_run_results(conn, run_id=run.run_id, context_mode=ContextMode.CODE_ONLY)
        assert "export_filters" not in unfiltered
        assert len(unfiltered["cross_provider_datasets"]["code_only"]) == 3
