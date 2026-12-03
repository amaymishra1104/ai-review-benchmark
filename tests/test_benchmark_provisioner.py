"""Tests for migration 002, per-attempt repo provisioning, crash recovery, and archival."""

from contextlib import closing
from concurrent.futures import ThreadPoolExecutor
import logging
import multiprocessing
import os
from pathlib import Path
import pickle
import shutil
import sqlite3
import threading
import time

import pytest

from benchmark.cases import discover_case_fixtures, load_case_fixture
from benchmark.db import (
    DEFAULT_MIGRATIONS_DIR,
    connect,
    current_schema_version,
    initialize_database,
    migrate,
)
from benchmark.equivalence import (
    PINNED_PILOT_BASE_COMMIT,
    PINNED_PILOT_BASE_REF,
    inspect_local_snapshot,
)
from benchmark.errors import ConflictError, InvalidStateTransitionError, ValidationError
from benchmark.github_client import (
    FakeGitHubClient,
    GitCommit,
    GitHubAmbiguousError,
    GitHubNotFoundError,
    GitTree,
)
from benchmark.models import (
    ContextMode,
    PRState,
    RepoLifecycleState,
    validate_pr_transition,
    validate_repo_transition,
)
from benchmark.provisioner import BenchmarkProvisioner, build_attempt_repo_name
from benchmark.repository import BenchmarkRepository


def test_migration_002_upgrades_fresh_phase2_database_atomically(tmp_path: Path) -> None:
    mig_dir = tmp_path / "migrations"
    mig_dir.mkdir()
    shutil.copyfile(DEFAULT_MIGRATIONS_DIR / "001_initial.sql", mig_dir / "001_initial.sql")

    db_path = tmp_path / "upgrade.sqlite"
    with closing(connect(db_path)) as conn:
        assert migrate(conn, migrations_dir=mig_dir) == 1
        repo = BenchmarkRepository(conn)
        run = repo.create_run(config={"phase": 2})
        repo.register_provider(provider_id="coderabbit", name="CodeRabbit")
        repo.register_case_fixture(load_case_fixture("01"))
        attempt = repo.create_attempt(run_id=run.run_id, provider_id="coderabbit", case_id="01")

        # Upgrade to Phase 3A migration 002 on existing Phase 2 data.
        shutil.copyfile(
            DEFAULT_MIGRATIONS_DIR / "002_phase3_provisioning_collection.sql",
            mig_dir / "002_phase3_provisioning_collection.sql",
        )
        assert migrate(conn, migrations_dir=mig_dir) == 2
        assert current_schema_version(conn) == 2
        assert repo.get_attempt(attempt.attempt_id) == attempt

        tables = {
            row[0]
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall()
        }
        assert {
            "provider_repos",
            "provisioned_prs",
            "pr_equivalence_records",
            "collection_checkpoints",
            "observed_events",
            "provisioning_leases",
        }.issubset(tables)


def test_provision_attempt_creates_isolated_private_repo_and_pr(tmp_path: Path) -> None:
    github = FakeGitHubClient(default_owner="test-owner")
    github.granted_apps_by_default.add("coderabbitai")

    with closing(initialize_database(tmp_path / "prov.sqlite")) as conn:
        repo = BenchmarkRepository(conn)
        run = repo.create_run(config={"batch": "pilot", "context_mode": "code_only"})
        repo.register_provider(
            provider_id="coderabbit",
            name="CodeRabbit",
            config={"app_slug": "coderabbitai"},
        )
        repo.register_case_fixture(load_case_fixture("01"))
        attempt = repo.create_attempt(run_id=run.run_id, provider_id="coderabbit", case_id="01")

        provisioner = BenchmarkProvisioner(conn, github)
        res = provisioner.provision_attempt(attempt.attempt_id, owner="test-owner")

        assert res.awaiting_app_access is False
        assert res.repo.attempt_id == attempt.attempt_id
        assert res.repo.is_private is True
        assert res.repo.lifecycle_state == RepoLifecycleState.PR_OPENED
        assert res.pr is not None
        assert res.pr.pr_state == PRState.PR_OPENED
        assert res.pr.pr_number == 1
        assert res.equivalence is not None
        assert res.equivalence.changed_files == ("reports.py",)

        remote_pr = github.find_pr_by_head(res.repo.full_name, res.pr.branch_name)
        assert remote_pr is not None
        assert remote_pr.draft is False
        assert remote_pr.base_ref == "main"

        # Calling provision_attempt again is idempotent and creates no duplicate repo or PR.
        res_again = provisioner.provision_attempt(attempt.attempt_id, owner="test-owner")
        assert res_again.repo.repo_id == res.repo.repo_id
        assert res_again.pr == res.pr
        assert len(github.list_pull_requests(res.repo.full_name)) == 1


def test_provision_recovers_after_interrupted_repo_creation(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    github = FakeGitHubClient(default_owner="test-owner")
    github.granted_apps_by_default.add("greptile-bot")

    with closing(initialize_database(tmp_path / "recover_repo.sqlite")) as conn:
        repo = BenchmarkRepository(conn)
        run = repo.create_run(config={"batch": "recover"})
        repo.register_provider(
            provider_id="greptile",
            name="Greptile",
            config={"app_slug": "greptile-bot"},
        )
        repo.register_case_fixture(load_case_fixture("02"))
        attempt = repo.create_attempt(run_id=run.run_id, provider_id="greptile", case_id="02")

        # Simulate crash right after remote repo creation + base push, before DB insert.
        expected_repo_name = build_attempt_repo_name(
            run_id=run.run_id,
            provider_id="greptile",
            case_id="02",
            attempt_number=1,
            attempt_id=attempt.attempt_id,
        )
        remote_repo = github.create_private_repo(expected_repo_name)
        github.push_ref(
            remote_repo.full_name,
            local_repo_root=repo_root,
            local_ref=PINNED_PILOT_BASE_REF,
            remote_branch="main",
            expected_commit=PINNED_PILOT_BASE_COMMIT,
        )

        provisioner = BenchmarkProvisioner(conn, github)
        res = provisioner.provision_attempt(attempt.attempt_id, owner="test-owner")
        assert res.repo.full_name == remote_repo.full_name
        assert res.repo.metadata["adopted"] is True
        assert res.pr is not None and res.pr.pr_number == 1

        # Contaminated existing remote repo (extra file or wrong commit) must NOT be adopted.
        attempt_bad = repo.create_attempt(
            run_id=run.run_id,
            provider_id="greptile",
            case_id="02",
            extra_inputs={"variant": "bad-remote"},
        )
        bad_name = build_attempt_repo_name(
            run_id=run.run_id,
            provider_id="greptile",
            case_id="02",
            attempt_number=1,
            attempt_id=attempt_bad.attempt_id,
        )
        bad_remote = github.create_private_repo(bad_name)
        github.seed_repo_objects(
            bad_remote.full_name,
            commit=GitCommit(sha="deadbeef" * 5, tree_sha="cafebabe" * 5, message="foreign"),
            tree=GitTree(sha="cafebabe" * 5, truncated=False, entries=()),
            blobs={},
            branch="main",
        )
        with pytest.raises(ConflictError, match="unexpected main commit"):
            provisioner.provision_attempt(attempt_bad.attempt_id, owner="test-owner")


def test_provision_recovers_after_branch_push_and_adopts_existing_pr(tmp_path: Path) -> None:
    github = FakeGitHubClient(default_owner="test-owner")
    github.granted_apps_by_default.add("proofline-bot")

    with closing(initialize_database(tmp_path / "recover_pr.sqlite")) as conn:
        repo = BenchmarkRepository(conn)
        run = repo.create_run(config={"batch": "recover-pr"})
        repo.register_provider(
            provider_id="proofline",
            name="Proofline",
            config={"app_slug": "proofline-bot"},
        )
        fixture = load_case_fixture("03")
        repo.register_case_fixture(fixture)
        attempt = repo.create_attempt(run_id=run.run_id, provider_id="proofline", case_id="03")

        provisioner = BenchmarkProvisioner(conn, github)
        # First pass provisions normally.
        first = provisioner.provision_attempt(attempt.attempt_id, owner="test-owner")
        assert first.pr is not None

        # Simulate crash after PR was opened on GitHub by rolling back provisioned_prs PR info only.
        conn.execute(
            "UPDATE provisioned_prs SET pr_number = NULL, pr_url = NULL, pr_state = 'branch_pushed' WHERE attempt_id = ?",
            (attempt.attempt_id,),
        )
        conn.execute(
            "UPDATE provider_repos SET lifecycle_state = 'seeded' WHERE attempt_id = ?",
            (attempt.attempt_id,),
        )

        recovered = provisioner.provision_attempt(attempt.attempt_id, owner="test-owner")
        assert recovered.pr is not None
        assert recovered.pr.pr_number == first.pr.pr_number
        assert recovered.pr.pr_state == PRState.PR_OPENED
        assert len(github.list_pull_requests(first.repo.full_name)) == 1


def test_provision_pauses_in_awaiting_app_access_and_resumes_when_granted(
    tmp_path: Path,
) -> None:
    github = FakeGitHubClient(default_owner="test-owner")

    with closing(initialize_database(tmp_path / "app_access.sqlite")) as conn:
        repo = BenchmarkRepository(conn)
        run = repo.create_run(config={"batch": "app-check"})
        repo.register_provider(
            provider_id="coderabbit",
            name="CodeRabbit",
            config={"app_slug": "coderabbitai"},
        )
        repo.register_case_fixture(load_case_fixture("04"))
        attempt = repo.create_attempt(run_id=run.run_id, provider_id="coderabbit", case_id="04")

        provisioner = BenchmarkProvisioner(conn, github)
        waiting = provisioner.provision_attempt(attempt.attempt_id, owner="test-owner")
        assert waiting.awaiting_app_access is True
        assert waiting.repo.lifecycle_state == RepoLifecycleState.AWAITING_APP_ACCESS
        assert waiting.pr is None
        assert github.list_pull_requests(waiting.repo.full_name) == []

        # Operator grants GitHub App access to the isolated repo, then re-runs provision_attempt.
        github.grant_app_access(waiting.repo.full_name, "coderabbitai")
        completed = provisioner.provision_attempt(attempt.attempt_id, owner="test-owner")
        assert completed.awaiting_app_access is False
        assert completed.repo.lifecycle_state == RepoLifecycleState.PR_OPENED
        assert completed.pr is not None and completed.pr.pr_number == 1


def test_retry_attempt_receives_completely_fresh_private_repository(tmp_path: Path) -> None:
    github = FakeGitHubClient(default_owner="test-owner")
    github.granted_apps_by_default.add("greptile-bot")

    with closing(initialize_database(tmp_path / "retry_iso.sqlite")) as conn:
        repo = BenchmarkRepository(conn)
        run = repo.create_run(config={"batch": "retry"})
        repo.register_provider(
            provider_id="greptile",
            name="Greptile",
            config={"app_slug": "greptile-bot"},
        )
        repo.register_case_fixture(load_case_fixture("05"))

        attempt1 = repo.create_attempt(run_id=run.run_id, provider_id="greptile", case_id="05")
        provisioner = BenchmarkProvisioner(conn, github)
        res1 = provisioner.provision_attempt(attempt1.attempt_id, owner="test-owner")
        repo.claim_attempt(attempt1.attempt_id)
        repo.fail_attempt(attempt1.attempt_id, error_category="timeout", error_message="timed out")

        attempt2 = repo.retry_attempt(attempt1.attempt_id)
        res2 = provisioner.provision_attempt(attempt2.attempt_id, owner="test-owner")

        assert res2.repo.repo_id != res1.repo.repo_id
        assert res2.repo.full_name != res1.repo.full_name
        assert res2.repo.attempt_id == attempt2.attempt_id
        assert provisioner.get_repo_for_attempt(attempt1.attempt_id) == res1.repo
        assert provisioner.get_pr_for_attempt(attempt1.attempt_id) == res1.pr
        assert len(github.repos) == 2


def test_archive_and_confirmation_gated_deletion(tmp_path: Path) -> None:
    github = FakeGitHubClient(default_owner="test-owner")
    github.granted_apps_by_default.add("proofline-bot")

    with closing(initialize_database(tmp_path / "lifecycle.sqlite")) as conn:
        repo = BenchmarkRepository(conn)
        run = repo.create_run(config={"batch": "cleanup"})
        repo.register_provider(
            provider_id="proofline",
            name="Proofline",
            config={"app_slug": "proofline-bot"},
        )
        repo.register_case_fixture(load_case_fixture("06"))
        attempt = repo.create_attempt(run_id=run.run_id, provider_id="proofline", case_id="06")

        provisioner = BenchmarkProvisioner(conn, github)
        res = provisioner.provision_attempt(attempt.attempt_id, owner="test-owner")

        # Archival marks remote and local state archived while preserving the repo and PR.
        archived = provisioner.archive_repository(attempt.attempt_id)
        assert archived.lifecycle_state == RepoLifecycleState.ARCHIVED
        assert github.get_repo("test-owner", res.repo.repo_name).archived is True

        # Deletion requires confirm is exactly True (not just truthy) and exact expected_full_name.
        with pytest.raises(ValidationError, match="explicit operator confirmation"):
            provisioner.delete_repository(
                attempt.attempt_id, expected_full_name=res.repo.full_name
            )
        with pytest.raises(ValidationError, match="explicit operator confirmation"):
            provisioner.delete_repository(
                attempt.attempt_id,
                expected_full_name=res.repo.full_name,
                confirm="yes",  # type: ignore[arg-type]
            )
        with pytest.raises(ConflictError, match="Deletion target mismatch"):
            provisioner.delete_repository(
                attempt.attempt_id,
                expected_full_name="test-owner/wrong-repo",
                confirm=True,
            )
        assert github.get_repo("test-owner", res.repo.repo_name).archived is True

        deleted = provisioner.delete_repository(
            attempt.attempt_id,
            expected_full_name=res.repo.full_name,
            confirm=True,
        )
        assert deleted.lifecycle_state == RepoLifecycleState.DELETED
        with pytest.raises(GitHubNotFoundError):
            github.get_repo("test-owner", res.repo.repo_name)


def test_provisioning_all_three_providers_across_eight_cases_creates_24_isolated_repos(
    tmp_path: Path,
) -> None:
    github = FakeGitHubClient(default_owner="test-owner")
    providers = ("coderabbit", "greptile", "proofline")
    for pid in providers:
        github.granted_apps_by_default.add(f"{pid}-app")
    fixtures = discover_case_fixtures()

    with closing(initialize_database(tmp_path / "cohort24.sqlite")) as conn:
        repo = BenchmarkRepository(conn)
        run = repo.create_run(config={"batch": "3x8", "context_mode": "code_only"})
        for pid in providers:
            repo.register_provider(
                provider_id=pid,
                name=pid.title(),
                config={"app_slug": f"{pid}-app"},
            )
        for fixture in fixtures:
            repo.register_case_fixture(fixture)

        provisioner = BenchmarkProvisioner(conn, github)
        repo_names: list[str] = []
        for pid in providers:
            for fixture in fixtures:
                att = repo.create_attempt(
                    run_id=run.run_id,
                    provider_id=pid,
                    case_id=fixture.case_id,
                    context_mode="code_only",
                )
                res = provisioner.provision_attempt(
                    att.attempt_id, owner="test-owner", context_mode=ContextMode.CODE_ONLY
                )
                repo_names.append(res.repo.full_name)

        assert len(repo_names) == 24
        assert len(set(repo_names)) == 24
        assert len(github.repos) == 24


def test_provision_requires_app_slug_or_manual_audit_and_blocks_bypass(tmp_path: Path) -> None:
    github = FakeGitHubClient(default_owner="test-owner")

    with closing(initialize_database(tmp_path / "missing_slug.sqlite")) as conn:
        repo = BenchmarkRepository(conn)
        run = repo.create_run(config={"batch": "slug-check"})
        repo.register_provider(provider_id="unconfigured", name="Unconfigured", config={})
        repo.register_case_fixture(load_case_fixture("01"))
        attempt = repo.create_attempt(run_id=run.run_id, provider_id="unconfigured", case_id="01")

        provisioner = BenchmarkProvisioner(conn, github)
        with pytest.raises(ValidationError, match="app_slug"):
            provisioner.provision_attempt(attempt.attempt_id, owner="test-owner")
        assert github.repos == {}
        assert provisioner.get_pr_for_attempt(attempt.attempt_id) is None

        # Explicit auditable manual verification is allowed and recorded in metadata.
        repo.register_provider(
            provider_id="manual-prov",
            name="Manual Reviewer",
            config={
                "app_access_mode": "manual",
                "manual_app_access_verified": True,
                "app_access_verified_by": "operator-audit",
            },
        )
        attempt_manual = repo.create_attempt(
            run_id=run.run_id, provider_id="manual-prov", case_id="01"
        )
        res_manual = provisioner.provision_attempt(attempt_manual.attempt_id, owner="test-owner")
        assert res_manual.pr is not None
        assert res_manual.repo.metadata["app_access_verification"] == {
            "mode": "manual",
            "verified_by": "operator-audit",
        }

        # Resuming an awaiting_app_access attempt must not bypass via manual fallback without app_slug.
        repo.register_provider(
            provider_id="cr", name="CR", config={"app_slug": "coderabbitai"}
        )
        att_wait = repo.create_attempt(run_id=run.run_id, provider_id="cr", case_id="01")
        paused = provisioner.provision_attempt(att_wait.attempt_id, owner="test-owner")
        assert paused.repo.lifecycle_state == RepoLifecycleState.AWAITING_APP_ACCESS
        repo.register_provider(
            provider_id="cr",
            name="CR",
            config={
                "app_access_mode": "manual",
                "manual_app_access_verified": True,
                "app_access_verified_by": "bypass",
            },
        )
        with pytest.raises(ValidationError, match="awaiting_app_access"):
            provisioner.provision_attempt(att_wait.attempt_id, owner="test-owner")


def test_lifecycle_transition_guards_and_app_revocation_preserve_pr_opened(
    tmp_path: Path,
) -> None:
    with pytest.raises(InvalidStateTransitionError):
        validate_repo_transition(RepoLifecycleState.PR_OPENED, RepoLifecycleState.AWAITING_APP_ACCESS)
    with pytest.raises(InvalidStateTransitionError):
        validate_repo_transition(RepoLifecycleState.DELETED, RepoLifecycleState.SEEDED)
    with pytest.raises(InvalidStateTransitionError):
        validate_pr_transition(PRState.CLOSED, PRState.PR_OPENED)

    github = FakeGitHubClient(default_owner="test-owner")
    github.granted_apps_by_default.add("coderabbitai")

    with closing(initialize_database(tmp_path / "guards.sqlite")) as conn:
        repo = BenchmarkRepository(conn)
        run = repo.create_run(config={"batch": "guards"})
        repo.register_provider(
            provider_id="coderabbit",
            name="CodeRabbit",
            config={"app_slug": "coderabbitai"},
        )
        repo.register_case_fixture(load_case_fixture("04"))
        attempt = repo.create_attempt(run_id=run.run_id, provider_id="coderabbit", case_id="04")
        provisioner = BenchmarkProvisioner(conn, github)

        opened = provisioner.provision_attempt(attempt.attempt_id, owner="test-owner")
        assert opened.repo.lifecycle_state == RepoLifecycleState.PR_OPENED

        # Subsequent app revocation must NOT downgrade PR_OPENED -> AWAITING_APP_ACCESS.
        github.revoke_app_access(opened.repo.full_name, "coderabbitai")
        after_revoke = provisioner.provision_attempt(attempt.attempt_id, owner="test-owner")
        assert after_revoke.repo.lifecycle_state == RepoLifecycleState.PR_OPENED
        assert after_revoke.awaiting_app_access is True
        assert after_revoke.repo.metadata["app_access_issue"]["status"] == "revoked"
        assert after_revoke.pr == opened.pr

        # Idempotent parameter mismatch on owner or context_mode must raise ConflictError.
        with pytest.raises(ConflictError, match="conflicts with current parameters"):
            provisioner.provision_attempt(
                attempt.attempt_id,
                owner="test-owner",
                context_mode=ContextMode.SHARED_EVIDENCE,
            )

        # Archival transitions to terminal state; further provisioning must fail.
        archived = provisioner.archive_repository(attempt.attempt_id)
        assert archived.lifecycle_state == RepoLifecycleState.ARCHIVED
        with pytest.raises(InvalidStateTransitionError):
            provisioner.provision_attempt(attempt.attempt_id, owner="test-owner")


def test_ambiguous_post_recovery_and_org_repo_and_adoption_rejections(
    tmp_path: Path,
) -> None:
    class AmbiguousPostWrapper:
        """Simulates a POST succeeding remotely before raising GitHubAmbiguousError."""

        def __init__(self, inner: FakeGitHubClient) -> None:
            self._inner = inner
            self.fail_next_repo_post = False
            self.fail_next_pr_post = False

        def __getattr__(self, name: str) -> object:
            return getattr(self._inner, name)

        def create_private_repo(
            self, name: str, *, owner: str | None = None, description: str = ""
        ) -> object:
            self._inner.create_private_repo(name, owner=owner, description=description)
            if self.fail_next_repo_post:
                self.fail_next_repo_post = False
                raise GitHubAmbiguousError("timeout after repo creation", status_code=504)
            return self._inner.get_repo(owner or self._inner.default_owner, name)

        def create_pull_request(
            self,
            full_name: str,
            *,
            title: str,
            body: str,
            head: str,
            base: str = "main",
            draft: bool = False,
        ) -> object:
            self._inner.create_pull_request(
                full_name, title=title, body=body, head=head, base=base, draft=draft
            )
            if self.fail_next_pr_post:
                self.fail_next_pr_post = False
                raise GitHubAmbiguousError("timeout after PR creation", status_code=502)
            pr = self._inner.find_pr_by_head(full_name, head)
            assert pr is not None
            return pr

    raw_github = FakeGitHubClient(default_owner="test-owner", organizations=["acme-org"])
    raw_github.granted_apps_by_default.add("greptile-bot")
    wrapper = AmbiguousPostWrapper(raw_github)

    with closing(initialize_database(tmp_path / "ambiguous.sqlite")) as conn:
        repo = BenchmarkRepository(conn)
        run = repo.create_run(config={"batch": "ambiguous"})
        repo.register_provider(
            provider_id="greptile",
            name="Greptile",
            config={"app_slug": "greptile-bot"},
        )
        repo.register_case_fixture(load_case_fixture("01"))
        attempt = repo.create_attempt(run_id=run.run_id, provider_id="greptile", case_id="01")

        provisioner = BenchmarkProvisioner(conn, wrapper)  # type: ignore[arg-type]

        # Ambiguous POST during repo creation in an organization, followed by clean recovery.
        wrapper.fail_next_repo_post = True
        with pytest.raises(GitHubAmbiguousError):
            provisioner.provision_attempt(attempt.attempt_id, owner="acme-org")

        wrapper.fail_next_pr_post = True
        with pytest.raises(GitHubAmbiguousError):
            provisioner.provision_attempt(attempt.attempt_id, owner="acme-org")

        recovered = provisioner.provision_attempt(attempt.attempt_id, owner="acme-org")
        assert recovered.repo.owner == "acme-org"
        assert recovered.repo.full_name.startswith("acme-org/")
        assert recovered.pr is not None and recovered.pr.pr_number == 1
        assert len(raw_github.list_pull_requests(recovered.repo.full_name)) == 1

        # Reject adopting an existing remote repository that has unexpected branches or PRs.
        att_bad = repo.create_attempt(
            run_id=run.run_id,
            provider_id="greptile",
            case_id="01",
            extra_inputs={"case": "unexpected-branch"},
        )
        bad_name = build_attempt_repo_name(
            run_id=run.run_id,
            provider_id="greptile",
            case_id="01",
            attempt_number=1,
            attempt_id=att_bad.attempt_id,
        )
        bad_remote = raw_github.create_private_repo(bad_name, owner="acme-org")
        base_snap = inspect_local_snapshot(Path(__file__).resolve().parents[1], PINNED_PILOT_BASE_REF)
        raw_github.seed_repo_objects(
            bad_remote.full_name,
            commit=GitCommit(sha=base_snap.commit_sha, tree_sha=base_snap.tree_sha, message="base"),
            tree=GitTree(sha=base_snap.tree_sha, truncated=False, entries=base_snap.entries),
            blobs=base_snap.blobs,
            branch="main",
        )
        raw_github.seed_repo_objects(
            bad_remote.full_name,
            commit=GitCommit(sha=base_snap.commit_sha, tree_sha=base_snap.tree_sha, message="extra"),
            tree=GitTree(sha=base_snap.tree_sha, truncated=False, entries=base_snap.entries),
            blobs=base_snap.blobs,
            branch="stray-branch",
        )
        with pytest.raises(ConflictError, match="unexpected branches"):
            provisioner.provision_attempt(att_bad.attempt_id, owner="acme-org")


def test_adoption_rejects_bad_remote_pr_states_and_remote_ref_drift(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    github = FakeGitHubClient(default_owner="test-owner")
    github.granted_apps_by_default.add("proofline-bot")

    with closing(initialize_database(tmp_path / "bad_pr_adopt.sqlite")) as conn:
        repo = BenchmarkRepository(conn)
        run = repo.create_run(config={"batch": "adopt-guards"})
        repo.register_provider(
            provider_id="proofline",
            name="Proofline",
            config={"app_slug": "proofline-bot"},
        )
        fixture = load_case_fixture("02")
        repo.register_case_fixture(fixture)
        provisioner = BenchmarkProvisioner(conn, github)

        # 1. Existing remote repo with a pre-existing PR must NOT be adopted pre-DB-insert.
        att_pre_pr = repo.create_attempt(
            run_id=run.run_id, provider_id="proofline", case_id="02", extra_inputs={"v": 1}
        )
        rname = build_attempt_repo_name(
            run_id=run.run_id,
            provider_id="proofline",
            case_id="02",
            attempt_number=1,
            attempt_id=att_pre_pr.attempt_id,
        )
        remote_r = github.create_private_repo(rname)
        base_snap = inspect_local_snapshot(repo_root, PINNED_PILOT_BASE_REF)
        github.seed_repo_objects(
            remote_r.full_name,
            commit=GitCommit(sha=base_snap.commit_sha, tree_sha=base_snap.tree_sha, message="base"),
            tree=GitTree(sha=base_snap.tree_sha, truncated=False, entries=base_snap.entries),
            blobs=base_snap.blobs,
            branch="main",
        )
        github.seed_repo_objects(
            remote_r.full_name,
            commit=GitCommit(sha=base_snap.commit_sha, tree_sha=base_snap.tree_sha, message="feat"),
            tree=GitTree(sha=base_snap.tree_sha, truncated=False, entries=base_snap.entries),
            blobs=base_snap.blobs,
            branch="feat",
        )
        github.create_pull_request(
            remote_r.full_name, title="stray", body="stray", head="feat", base="main"
        )
        with pytest.raises(ConflictError, match="already has pull requests"):
            provisioner.provision_attempt(att_pre_pr.attempt_id, owner="test-owner")

        # 2. Existing PR on feature branch that is closed/draft must be rejected during PR adoption.
        att_closed = repo.create_attempt(
            run_id=run.run_id, provider_id="proofline", case_id="02", extra_inputs={"v": 2}
        )
        opened = provisioner.provision_attempt(att_closed.attempt_id, owner="test-owner")
        assert opened.pr is not None and opened.pr.pr_number is not None
        github.close_pull_request(opened.repo.full_name, opened.pr.pr_number)
        conn.execute(
            "UPDATE provisioned_prs SET pr_number = NULL, pr_url = NULL, pr_state = 'branch_pushed' WHERE attempt_id = ?",
            (att_closed.attempt_id,),
        )
        conn.execute(
            "UPDATE provider_repos SET lifecycle_state = 'seeded' WHERE attempt_id = ?",
            (att_closed.attempt_id,),
        )
        with pytest.raises(ConflictError, match="expected 'open'"):
            provisioner.provision_attempt(att_closed.attempt_id, owner="test-owner")

        # 3. Remote main branch drift before equivalence verification must raise ConflictError.
        att_drift = repo.create_attempt(
            run_id=run.run_id, provider_id="proofline", case_id="02", extra_inputs={"v": 3}
        )
        opened_drift = provisioner.provision_attempt(att_drift.attempt_id, owner="test-owner")
        github.repos[opened_drift.repo.full_name].branches["main"] = "0" * 40
        with pytest.raises(ConflictError, match="Remote branch 'main'"):
            provisioner.provision_attempt(att_drift.attempt_id, owner="test-owner")


def test_provision_rejects_closed_or_failed_pr_state_before_calling_create_pull_request(
    tmp_path: Path,
) -> None:
    class SpyGitHubClient:
        def __init__(self, inner: FakeGitHubClient) -> None:
            self._inner = inner
            self.create_pr_calls = 0
            self.find_pr_calls = 0

        def __getattr__(self, name: str) -> object:
            return getattr(self._inner, name)

        def find_pr_by_head(self, full_name: str, head_branch: str) -> object:
            self.find_pr_calls += 1
            return self._inner.find_pr_by_head(full_name, head_branch)

        def create_pull_request(self, *args: object, **kwargs: object) -> object:
            self.create_pr_calls += 1
            return self._inner.create_pull_request(*args, **kwargs)  # type: ignore[arg-type]

    raw_github = FakeGitHubClient(default_owner="test-owner")
    raw_github.granted_apps_by_default.add("proofline-bot")
    spy = SpyGitHubClient(raw_github)

    with closing(initialize_database(tmp_path / "pr_state_guard.sqlite")) as conn:
        repo = BenchmarkRepository(conn)
        run = repo.create_run(config={"batch": "pr-guard"})
        repo.register_provider(
            provider_id="proofline",
            name="Proofline",
            config={"app_slug": "proofline-bot"},
        )
        repo.register_case_fixture(load_case_fixture("01"))
        provisioner = BenchmarkProvisioner(conn, spy)  # type: ignore[arg-type]

        for bad_state in (PRState.CLOSED.value, PRState.FAILED.value):
            att = repo.create_attempt(
                run_id=run.run_id,
                provider_id="proofline",
                case_id="01",
                extra_inputs={"bad_pr": bad_state},
            )
            opened = provisioner.provision_attempt(att.attempt_id, owner="test-owner")
            assert opened.pr is not None
            before_create = spy.create_pr_calls
            before_find = spy.find_pr_calls

            conn.execute(
                "UPDATE provisioned_prs SET pr_state = ? WHERE attempt_id = ?",
                (bad_state, att.attempt_id),
            )
            conn.execute(
                "UPDATE provider_repos SET lifecycle_state = 'seeded' WHERE attempt_id = ?",
                (att.attempt_id,),
            )

            with pytest.raises(InvalidStateTransitionError):
                provisioner.provision_attempt(att.attempt_id, owner="test-owner")
            assert spy.create_pr_calls == before_create
            assert spy.find_pr_calls == before_find


def test_concurrent_provisioning_on_same_attempt_id_converges_safely(tmp_path: Path) -> None:
    db_path = tmp_path / "concurrent_prov.sqlite"
    github = FakeGitHubClient(default_owner="test-owner")
    github.granted_apps_by_default.add("coderabbitai")

    with closing(initialize_database(db_path)) as conn:
        repo = BenchmarkRepository(conn)
        run = repo.create_run(config={"batch": "concurrent-prov"})
        repo.register_provider(
            provider_id="coderabbit",
            name="CodeRabbit",
            config={"app_slug": "coderabbitai"},
        )
        repo.register_case_fixture(load_case_fixture("01"))
        attempt = repo.create_attempt(run_id=run.run_id, provider_id="coderabbit", case_id="01")

    barrier = threading.Barrier(2)

    def worker() -> object:
        with closing(connect(db_path)) as worker_conn:
            provisioner = BenchmarkProvisioner(worker_conn, github)
            barrier.wait(timeout=5)
            return provisioner.provision_attempt(attempt.attempt_id, owner="test-owner")

    with ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(worker)
        f2 = pool.submit(worker)
        res1 = f1.result()
        res2 = f2.result()

    assert res1 == res2
    assert len(github.repos) == 1
    assert len(github.list_pull_requests(res1.repo.full_name)) == 1
    with closing(connect(db_path)) as check_conn:
        repo_count = check_conn.execute(
            "SELECT COUNT(*) FROM provider_repos WHERE attempt_id = ?", (attempt.attempt_id,)
        ).fetchone()[0]
        pr_count = check_conn.execute(
            "SELECT COUNT(*) FROM provisioned_prs WHERE attempt_id = ?", (attempt.attempt_id,)
        ).fetchone()[0]
        eq_count = check_conn.execute(
            "SELECT COUNT(*) FROM pr_equivalence_records WHERE attempt_id = ?",
            (attempt.attempt_id,),
        ).fetchone()[0]
        assert (repo_count, pr_count, eq_count) == (1, 1, 1)


class _CrossProcessFakeGitHubClient:
    """File-backed GitHubClient sharing FakeGitHubClient state across OS processes."""

    def __init__(
        self,
        state_path: str,
        lock: object,
        *,
        hold_on_first_create_seconds: float = 0.0,
        crash_after_create_repo: bool = False,
        crash_before_push_main: bool = False,
        crash_after_push_branch: bool = False,
        entered_event: object | None = None,
        op_log_path: str | None = None,
        worker_label: str = "",
    ) -> None:
        self._state_path = state_path
        self._lock = lock
        self._hold_on_first_create_seconds = hold_on_first_create_seconds
        self._crash_after_create_repo = crash_after_create_repo
        self._crash_before_push_main = crash_before_push_main
        self._crash_after_push_branch = crash_after_push_branch
        self._entered_event = entered_event
        self._op_log_path = op_log_path
        self._worker_label = worker_label

    def _call(self, method_name: str, *args: object, **kwargs: object) -> object:
        with self._lock:  # type: ignore[attr-defined]
            if self._op_log_path is not None:
                with open(self._op_log_path, "a", encoding="utf-8") as log_fh:
                    detail = kwargs.get("remote_branch") or (args[0] if args else "")
                    log_fh.write(f"{self._worker_label}:{method_name}:{detail}\n")
            with open(self._state_path, "rb") as fh:
                client: FakeGitHubClient = pickle.load(fh)
            result = getattr(client, method_name)(*args, **kwargs)
            with open(self._state_path, "wb") as fh:
                pickle.dump(client, fh)
            return result

    def create_private_repo(
        self, name: str, *, owner: str | None = None, description: str = ""
    ) -> object:
        if self._hold_on_first_create_seconds > 0:
            time.sleep(self._hold_on_first_create_seconds)
        repo = self._call("create_private_repo", name, owner=owner, description=description)
        if self._entered_event is not None and self._crash_after_create_repo:
            self._entered_event.set()  # type: ignore[attr-defined]
        if self._crash_after_create_repo:
            os._exit(99)
        return repo

    def push_ref(
        self,
        full_name: str,
        *,
        local_repo_root: Path,
        local_ref: str,
        remote_branch: str,
        expected_commit: str,
    ) -> object:
        if self._crash_before_push_main and remote_branch == "main":
            if self._entered_event is not None:
                self._entered_event.set()  # type: ignore[attr-defined]
            os._exit(97)
        branch = self._call(
            "push_ref",
            full_name,
            local_repo_root=local_repo_root,
            local_ref=local_ref,
            remote_branch=remote_branch,
            expected_commit=expected_commit,
        )
        if self._crash_after_push_branch and remote_branch != "main":
            if self._entered_event is not None:
                self._entered_event.set()  # type: ignore[attr-defined]
            os._exit(98)
        return branch

    def __getattr__(self, name: str) -> object:
        if name.startswith("__"):
            raise AttributeError(name)
        return lambda *args, **kwargs: self._call(name, *args, **kwargs)


def _mp_race_provision_worker(
    db_path: str,
    state_path: str,
    lock: object,
    attempt_id: str,
    owner: str,
    worker_id: str,
    hold_seconds: float,
    barrier: object,
    result_queue: object,
) -> None:
    try:
        github = _CrossProcessFakeGitHubClient(
            state_path, lock, hold_on_first_create_seconds=hold_seconds
        )
        with closing(connect(db_path)) as conn:
            provisioner = BenchmarkProvisioner(conn, github)  # type: ignore[arg-type]
            barrier.wait(timeout=15)  # type: ignore[attr-defined]
            res = provisioner.provision_attempt(
                attempt_id, owner=owner, lease_owner_id=worker_id, lease_ttl_seconds=30.0
            )
            result_queue.put(("ok", worker_id, res.repo.full_name, res.pr.pr_number if res.pr else None))  # type: ignore[attr-defined]
    except Exception as exc:
        result_queue.put(("err", worker_id, type(exc).__name__, str(exc)))  # type: ignore[attr-defined]


def _mp_crash_provision_worker(
    db_path: str,
    state_path: str,
    lock: object,
    attempt_id: str,
    owner: str,
    worker_id: str,
    ttl_seconds: float,
    entered_event: object,
    crash_mode: str = "after_create_repo",
    op_log_path: str | None = None,
) -> None:
    github = _CrossProcessFakeGitHubClient(
        state_path,
        lock,
        crash_after_create_repo=(crash_mode == "after_create_repo"),
        crash_before_push_main=(crash_mode == "before_push_main"),
        crash_after_push_branch=(crash_mode == "after_push_branch"),
        entered_event=entered_event,
        op_log_path=op_log_path,
        worker_label=worker_id,
    )
    with closing(connect(db_path)) as conn:
        provisioner = BenchmarkProvisioner(conn, github)  # type: ignore[arg-type]
        provisioner.provision_attempt(
            attempt_id, owner=owner, lease_owner_id=worker_id, lease_ttl_seconds=ttl_seconds
        )


def _mp_recover_with_clock_worker(
    db_path: str,
    state_path: str,
    lock: object,
    attempt_id: str,
    owner: str,
    worker_id: str,
    clock_offset_seconds: float,
    result_queue: object,
    op_log_path: str | None = None,
) -> None:
    try:
        github = _CrossProcessFakeGitHubClient(
            state_path,
            lock,
            op_log_path=op_log_path,
            worker_label=worker_id,
        )
        with closing(connect(db_path)) as conn:
            provisioner = BenchmarkProvisioner(
                conn,
                github,  # type: ignore[arg-type]
                clock_fn=lambda: time.time() + clock_offset_seconds,
            )
            res = provisioner.provision_attempt(
                attempt_id, owner=owner, lease_owner_id=worker_id, lease_ttl_seconds=30.0
            )
            result_queue.put(("ok", worker_id, res.repo.full_name, res.pr.pr_number if res.pr else None))  # type: ignore[attr-defined]
    except Exception as exc:
        result_queue.put(("err", worker_id, type(exc).__name__, str(exc)))  # type: ignore[attr-defined]


def _mp_release_lease_worker(
    db_path: str,
    state_path: str,
    lock: object,
    attempt_id: str,
    owner_id: str,
    generation: int,
    result_queue: object,
) -> None:
    try:
        github = _CrossProcessFakeGitHubClient(state_path, lock)
        with closing(connect(db_path)) as conn:
            provisioner = BenchmarkProvisioner(conn, github)  # type: ignore[arg-type]
            released = provisioner.release_provisioning_lease(
                attempt_id, owner_id=owner_id, generation=generation
            )
            result_queue.put(("ok", released))  # type: ignore[attr-defined]
    except Exception as exc:
        result_queue.put(("err", type(exc).__name__, str(exc)))  # type: ignore[attr-defined]


def test_multiprocess_simultaneous_provisioning_enforces_exclusive_lease(tmp_path: Path) -> None:
    ctx = multiprocessing.get_context("spawn")
    db_path = tmp_path / "mp_race.sqlite"
    state_path = tmp_path / "mp_remote.pkl"

    github = FakeGitHubClient(default_owner="test-owner")
    github.granted_apps_by_default.add("coderabbitai")
    with open(state_path, "wb") as fh:
        pickle.dump(github, fh)

    with closing(initialize_database(db_path)) as conn:
        repo = BenchmarkRepository(conn)
        run = repo.create_run(config={"batch": "mp-race"})
        repo.register_provider(
            provider_id="coderabbit",
            name="CodeRabbit",
            config={"app_slug": "coderabbitai"},
        )
        repo.register_case_fixture(load_case_fixture("01"))
        attempt = repo.create_attempt(run_id=run.run_id, provider_id="coderabbit", case_id="01")

    state_lock = ctx.Lock()
    barrier = ctx.Barrier(2)
    result_queue = ctx.Queue()

    p1 = ctx.Process(
        target=_mp_race_provision_worker,
        args=(
            str(db_path),
            str(state_path),
            state_lock,
            attempt.attempt_id,
            "test-owner",
            "proc-1",
            0.8,
            barrier,
            result_queue,
        ),
    )
    p2 = ctx.Process(
        target=_mp_race_provision_worker,
        args=(
            str(db_path),
            str(state_path),
            state_lock,
            attempt.attempt_id,
            "test-owner",
            "proc-2",
            0.8,
            barrier,
            result_queue,
        ),
    )
    p1.start()
    p2.start()
    p1.join(timeout=30)
    p2.join(timeout=30)
    assert p1.exitcode == 0 and p2.exitcode == 0

    outcomes = [result_queue.get(timeout=5), result_queue.get(timeout=5)]
    winners = [o for o in outcomes if o[0] == "ok"]
    losers = [o for o in outcomes if o[0] == "err"]
    assert len(winners) == 1
    assert len(losers) == 1
    assert losers[0][2] == "ConflictError"
    assert "active provisioning lease" in losers[0][3]

    with open(state_path, "rb") as fh:
        final_github: FakeGitHubClient = pickle.load(fh)
    assert len(final_github.repos) == 1
    repo_full_name = next(iter(final_github.repos))
    assert len(final_github.list_pull_requests(repo_full_name)) == 1
    with closing(connect(db_path)) as check_conn:
        provisioner = BenchmarkProvisioner(check_conn, final_github)
        assert provisioner.get_provisioning_lease(attempt.attempt_id) is None
        assert check_conn.execute(
            "SELECT COUNT(*) FROM provider_repos WHERE attempt_id = ?", (attempt.attempt_id,)
        ).fetchone()[0] == 1


def test_multiprocess_crash_recovery_expired_lease_and_release_guards(tmp_path: Path) -> None:
    ctx = multiprocessing.get_context("spawn")
    db_path = tmp_path / "mp_crash.sqlite"
    state_path = tmp_path / "mp_crash_remote.pkl"

    github = FakeGitHubClient(default_owner="test-owner")
    github.granted_apps_by_default.add("greptile-bot")
    with open(state_path, "wb") as fh:
        pickle.dump(github, fh)

    with closing(initialize_database(db_path)) as conn:
        repo = BenchmarkRepository(conn)
        run = repo.create_run(config={"batch": "mp-crash"})
        repo.register_provider(
            provider_id="greptile",
            name="Greptile",
            config={"app_slug": "greptile-bot"},
        )
        repo.register_case_fixture(load_case_fixture("02"))
        attempt = repo.create_attempt(run_id=run.run_id, provider_id="greptile", case_id="02")

    state_lock = ctx.Lock()
    entered_event = ctx.Event()
    result_queue = ctx.Queue()

    # 1. Process A acquires a 60s lease, creates the remote repo, and crashes via os._exit(99).
    p_crash = ctx.Process(
        target=_mp_crash_provision_worker,
        args=(
            str(db_path),
            str(state_path),
            state_lock,
            attempt.attempt_id,
            "test-owner",
            "proc-crashed",
            60.0,
            entered_event,
        ),
    )
    p_crash.start()
    assert entered_event.wait(timeout=15)
    p_crash.join(timeout=15)
    assert p_crash.exitcode == 99

    # 2. While lease is still active, Process B cannot steal it OR release Process A's lease.
    p_steal_active = ctx.Process(
        target=_mp_recover_with_clock_worker,
        args=(
            str(db_path),
            str(state_path),
            state_lock,
            attempt.attempt_id,
            "test-owner",
            "proc-thief",
            0.0,
            result_queue,
        ),
    )
    p_steal_active.start()
    p_steal_active.join(timeout=15)
    steal_res = result_queue.get(timeout=5)
    assert steal_res[0] == "err" and steal_res[2] == "ConflictError"

    p_bad_release = ctx.Process(
        target=_mp_release_lease_worker,
        args=(
            str(db_path),
            str(state_path),
            state_lock,
            attempt.attempt_id,
            "proc-thief",
            1,
            result_queue,
        ),
    )
    p_bad_release.start()
    p_bad_release.join(timeout=15)
    rel_res = result_queue.get(timeout=5)
    assert rel_res[0] == "err" and rel_res[1] == "ConflictError"

    # 3. Once the lease expires (deterministic clock +120s), Process C recovers cleanly and adopts repo.
    p_recover = ctx.Process(
        target=_mp_recover_with_clock_worker,
        args=(
            str(db_path),
            str(state_path),
            state_lock,
            attempt.attempt_id,
            "test-owner",
            "proc-recover",
            120.0,
            result_queue,
        ),
    )
    p_recover.start()
    p_recover.join(timeout=30)
    assert p_recover.exitcode == 0
    rec_res = result_queue.get(timeout=5)
    assert rec_res[0] == "ok" and rec_res[1] == "proc-recover" and rec_res[3] == 1

    # 4. Old owner cannot release a lease after it expired / cleared.
    p_old_release = ctx.Process(
        target=_mp_release_lease_worker,
        args=(
            str(db_path),
            str(state_path),
            state_lock,
            attempt.attempt_id,
            "proc-crashed",
            1,
            result_queue,
        ),
    )
    p_old_release.start()
    p_old_release.join(timeout=15)
    old_rel = result_queue.get(timeout=5)
    assert old_rel[0] == "err" and old_rel[1] == "NotFoundError"

    with open(state_path, "rb") as fh:
        recovered_github: FakeGitHubClient = pickle.load(fh)
    assert len(recovered_github.repos) == 1
    repo_name = next(iter(recovered_github.repos))
    assert len(recovered_github.list_pull_requests(repo_name)) == 1
    with closing(connect(db_path)) as check_conn:
        provisioner = BenchmarkProvisioner(check_conn, recovered_github)
        repo_rec = provisioner.get_repo_for_attempt(attempt.attempt_id)
        assert repo_rec is not None and repo_rec.metadata["adopted"] is True
        assert provisioner.get_provisioning_lease(attempt.attempt_id) is None


def test_lease_generation_monotonicity_renewal_and_guards(tmp_path: Path) -> None:
    now = 1_000_000.0

    def clock() -> float:
        return now

    github = FakeGitHubClient(default_owner="test-owner")
    with closing(initialize_database(tmp_path / "lease_gen.sqlite")) as conn:
        repo = BenchmarkRepository(conn)
        run = repo.create_run(config={"batch": "gen"})
        repo.register_provider(
            provider_id="coderabbit",
            name="CodeRabbit",
            config={"app_slug": "coderabbitai"},
        )
        repo.register_case_fixture(load_case_fixture("01"))
        attempt = repo.create_attempt(run_id=run.run_id, provider_id="coderabbit", case_id="01")

        prov = BenchmarkProvisioner(conn, github, lease_ttl_seconds=10.0, clock_fn=clock)
        lease1 = prov.acquire_provisioning_lease(attempt.attempt_id, owner_id="worker-a")
        assert lease1.generation == 1
        assert lease1.expires_at_epoch == pytest.approx(1_000_010.0)

        # Renewal extends TTL while preserving generation and acquired_at.
        now = 1_000_006.0
        renewed = prov.renew_provisioning_lease(
            attempt.attempt_id, owner_id="worker-a", generation=1, lease_ttl_seconds=10.0
        )
        assert renewed.generation == 1
        assert renewed.acquired_at_epoch == pytest.approx(1_000_000.0)
        assert renewed.expires_at_epoch == pytest.approx(1_000_016.0)

        # Wrong owner or wrong generation cannot renew, validate, or release.
        with pytest.raises(ConflictError):
            prov.renew_provisioning_lease(attempt.attempt_id, owner_id="worker-b", generation=1)
        with pytest.raises(ConflictError):
            prov.renew_provisioning_lease(attempt.attempt_id, owner_id="worker-a", generation=2)
        with pytest.raises(ConflictError):
            prov.release_provisioning_lease(attempt.attempt_id, owner_id="worker-a", generation=2)
        with pytest.raises(ConflictError):
            prov.assert_provisioning_lease_valid(
                attempt.attempt_id, owner_id="worker-a", generation=2
            )

        # Expired lease cannot be renewed even by same owner+generation; takeover increments generation.
        now = 1_000_016.0
        with pytest.raises(ConflictError, match="expired"):
            prov.renew_provisioning_lease(attempt.attempt_id, owner_id="worker-a", generation=1)
        with pytest.raises(ConflictError, match="expired"):
            prov.assert_provisioning_lease_valid(
                attempt.attempt_id, owner_id="worker-a", generation=1
            )

        lease2 = prov.acquire_provisioning_lease(attempt.attempt_id, owner_id="worker-b")
        assert lease2.generation == 2

        # Old worker (gen=1) cannot release/renew/validate gen=2; even same owner name cannot pass gen=1.
        with pytest.raises(ConflictError):
            prov.release_provisioning_lease(attempt.attempt_id, owner_id="worker-b", generation=1)
        with pytest.raises(ConflictError):
            prov.renew_provisioning_lease(attempt.attempt_id, owner_id="worker-b", generation=1)

        assert prov.assert_provisioning_lease_valid(
            attempt.attempt_id, owner_id="worker-b", generation=2
        ).generation == 2
        assert prov.release_provisioning_lease(
            attempt.attempt_id, owner_id="worker-b", generation=2
        ) is True

        # Re-acquisition after clean release still increments monotonically to generation 3.
        lease3 = prov.acquire_provisioning_lease(attempt.attempt_id, owner_id="worker-a")
        assert lease3.generation == 3


def test_provision_attempt_heartbeat_renews_long_provisioning_and_stops_cleanly(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "hb_renew.sqlite"

    class _SlowMainPushGitHubClient(FakeGitHubClient):
        def __init__(self, **kwargs: object) -> None:
            super().__init__(**kwargs)  # type: ignore[arg-type]
            self.saw_contended_conflict = False

        def push_ref(
            self,
            full_name: str,
            *,
            local_repo_root: Path,
            local_ref: str,
            remote_branch: str,
            expected_commit: str,
        ) -> object:
            if remote_branch == "main":
                time.sleep(0.65)
                # Lease TTL is 0.25s; only heartbeat renewals keep another worker blocked here.
                with closing(connect(db_path)) as peer_conn:
                    peer = BenchmarkProvisioner(peer_conn, FakeGitHubClient(default_owner="test-owner"))
                    with pytest.raises(ConflictError, match="active provisioning lease"):
                        peer.acquire_provisioning_lease(attempt.attempt_id, owner_id="intruder")
                    self.saw_contended_conflict = True
            return super().push_ref(
                full_name,
                local_repo_root=local_repo_root,
                local_ref=local_ref,
                remote_branch=remote_branch,
                expected_commit=expected_commit,
            )

    github = _SlowMainPushGitHubClient(default_owner="test-owner")
    github.granted_apps_by_default.add("coderabbitai")

    with closing(initialize_database(db_path)) as conn:
        repo = BenchmarkRepository(conn)
        run = repo.create_run(config={"batch": "hb"})
        repo.register_provider(
            provider_id="coderabbit",
            name="CodeRabbit",
            config={"app_slug": "coderabbitai"},
        )
        repo.register_case_fixture(load_case_fixture("01"))
        attempt = repo.create_attempt(run_id=run.run_id, provider_id="coderabbit", case_id="01")

        provisioner = BenchmarkProvisioner(
            conn,
            github,
            lease_ttl_seconds=0.25,
            heartbeat_interval_seconds=0.06,
        )
        res = provisioner.provision_attempt(attempt.attempt_id, owner="test-owner")
        assert github.saw_contended_conflict is True
        assert res.pr is not None and res.pr.pr_number == 1
        assert provisioner.get_provisioning_lease(attempt.attempt_id) is None
        # Next lease gets generation 2 because the entire run stayed at generation 1 across renewals.
        assert (
            provisioner.acquire_provisioning_lease(attempt.attempt_id, owner_id="next").generation
            == 2
        )


def test_provision_attempt_heartbeat_loss_aborts_before_further_mutations(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    db_path = tmp_path / "hb_loss.sqlite"

    class _LeaseStolenDuringRepoCreateClient(FakeGitHubClient):
        def __init__(self, **kwargs: object) -> None:
            super().__init__(**kwargs)  # type: ignore[arg-type]
            self.push_calls = 0
            self.pr_calls = 0

        def create_private_repo(
            self, name: str, *, owner: str | None = None, description: str = ""
        ) -> object:
            created = super().create_private_repo(name, owner=owner, description=description)
            # Simulate an expired lease being superseded by another worker while paused.
            with closing(connect(db_path)) as intruder_conn:
                intruder_conn.execute("BEGIN IMMEDIATE")
                intruder_conn.execute(
                    """
                    UPDATE provisioning_leases
                    SET lease_owner_id = 'winner-b', generation = generation + 1,
                        expires_at_epoch = expires_at_epoch + 60.0
                    WHERE attempt_id = ?
                    """,
                    (attempt.attempt_id,),
                )
                intruder_conn.execute(
                    """
                    UPDATE provisioning_lease_counters
                    SET last_generation = last_generation + 1
                    WHERE attempt_id = ?
                    """,
                    (attempt.attempt_id,),
                )
                intruder_conn.execute("COMMIT")
            # Allow heartbeat to run, fail renewal, log warning, and flag lease loss.
            time.sleep(0.2)
            return created

        def push_ref(
            self,
            full_name: str,
            *,
            local_repo_root: Path,
            local_ref: str,
            remote_branch: str,
            expected_commit: str,
        ) -> object:
            self.push_calls += 1
            return super().push_ref(
                full_name,
                local_repo_root=local_repo_root,
                local_ref=local_ref,
                remote_branch=remote_branch,
                expected_commit=expected_commit,
            )

        def create_pull_request(
            self,
            full_name: str,
            *,
            title: str,
            body: str,
            head: str,
            base: str = "main",
            draft: bool = False,
        ) -> object:
            self.pr_calls += 1
            return super().create_pull_request(
                full_name, title=title, body=body, head=head, base=base, draft=draft
            )

    github = _LeaseStolenDuringRepoCreateClient(default_owner="test-owner")
    github.granted_apps_by_default.add("coderabbitai")

    with closing(initialize_database(db_path)) as conn:
        repo = BenchmarkRepository(conn)
        run = repo.create_run(config={"batch": "hb-loss"})
        repo.register_provider(
            provider_id="coderabbit",
            name="CodeRabbit",
            config={"app_slug": "coderabbitai"},
        )
        repo.register_case_fixture(load_case_fixture("01"))
        attempt = repo.create_attempt(run_id=run.run_id, provider_id="coderabbit", case_id="01")

        provisioner = BenchmarkProvisioner(
            conn,
            github,
            lease_ttl_seconds=0.4,
            heartbeat_interval_seconds=0.05,
        )
        with caplog.at_level(logging.WARNING, logger="benchmark.provisioner"):
            with pytest.raises(ConflictError, match="superseded|heartbeat lost"):
                provisioner.provision_attempt(
                    attempt.attempt_id, owner="test-owner", lease_owner_id="worker-a"
                )

        assert any("heartbeat failed" in rec.message for rec in caplog.records)
        assert github.push_calls == 0
        assert github.pr_calls == 0
        current_lease = provisioner.get_provisioning_lease(attempt.attempt_id)
        assert current_lease is not None
        assert current_lease.lease_owner_id == "winner-b"
        assert current_lease.generation == 2


def test_stale_worker_cannot_mutate_github_or_overwrite_newer_db_state(tmp_path: Path) -> None:
    db_path = tmp_path / "stale_fence.sqlite"
    fake_now = 2_000_000.0

    github = FakeGitHubClient(default_owner="test-owner")
    github.granted_apps_by_default.add("coderabbitai")

    with closing(initialize_database(db_path)) as conn:
        repo = BenchmarkRepository(conn)
        run = repo.create_run(config={"batch": "fencing"})
        repo.register_provider(
            provider_id="coderabbit",
            name="CodeRabbit",
            config={"app_slug": "coderabbitai"},
        )
        repo.register_case_fixture(load_case_fixture("01"))
        attempt = repo.create_attempt(run_id=run.run_id, provider_id="coderabbit", case_id="01")

        prov_a = BenchmarkProvisioner(
            conn, github, lease_ttl_seconds=10.0, clock_fn=lambda: fake_now
        )
        stale_lease = prov_a.acquire_provisioning_lease(attempt.attempt_id, owner_id="worker-a")
        assert stale_lease.generation == 1

        # Expire Worker A's lease; Worker B takes over at generation=2 and completes provisioning.
        fake_now += 20.0
        with closing(connect(db_path)) as conn_b:
            prov_b = BenchmarkProvisioner(
                conn_b, github, lease_ttl_seconds=30.0, clock_fn=lambda: fake_now
            )
            res_b = prov_b.provision_attempt(
                attempt.attempt_id, owner="test-owner", lease_owner_id="worker-b"
            )
            assert res_b.repo.lifecycle_state == RepoLifecycleState.PR_OPENED
            assert res_b.pr is not None and res_b.pr.pr_state == PRState.PR_OPENED

        # Even if Worker A later checks lease or attempts a fenced state overwrite, it fails.
        with pytest.raises(ConflictError):
            prov_a._require_active_ownership(stale_lease)
        with pytest.raises(ConflictError):
            prov_a._update_repo_state(
                res_b.repo.repo_id,
                RepoLifecycleState.FAILED,
                expected_lease=stale_lease,
            )
        # Re-check stored generation on DB rows matches Worker B's generation (2), untouched by Worker A.
        repo_gen = conn.execute(
            "SELECT lease_generation, lifecycle_state FROM provider_repos WHERE attempt_id = ?",
            (attempt.attempt_id,),
        ).fetchone()
        pr_gen = conn.execute(
            "SELECT lease_generation, pr_state FROM provisioned_prs WHERE attempt_id = ?",
            (attempt.attempt_id,),
        ).fetchone()
        assert tuple(repo_gen) == (2, RepoLifecycleState.PR_OPENED.value)
        assert tuple(pr_gen) == (2, PRState.PR_OPENED.value)


def test_multiprocess_crash_after_created_record_before_main_push_recovers(
    tmp_path: Path,
) -> None:
    ctx = multiprocessing.get_context("spawn")
    db_path = tmp_path / "mp_crash_created.sqlite"
    state_path = tmp_path / "mp_crash_created.pkl"
    op_log_path = tmp_path / "mp_crash_created_ops.log"

    github = FakeGitHubClient(default_owner="test-owner")
    github.granted_apps_by_default.add("coderabbitai")
    with open(state_path, "wb") as fh:
        pickle.dump(github, fh)

    with closing(initialize_database(db_path)) as conn:
        repo = BenchmarkRepository(conn)
        run = repo.create_run(config={"batch": "crash-before-main"})
        repo.register_provider(
            provider_id="coderabbit",
            name="CodeRabbit",
            config={"app_slug": "coderabbitai"},
        )
        repo.register_case_fixture(load_case_fixture("01"))
        attempt = repo.create_attempt(run_id=run.run_id, provider_id="coderabbit", case_id="01")

    state_lock = ctx.Lock()
    entered_event = ctx.Event()
    result_queue = ctx.Queue()

    p_crash = ctx.Process(
        target=_mp_crash_provision_worker,
        args=(
            str(db_path),
            str(state_path),
            state_lock,
            attempt.attempt_id,
            "test-owner",
            "proc-crash-main",
            30.0,
            entered_event,
            "before_push_main",
            str(op_log_path),
        ),
    )
    p_crash.start()
    assert entered_event.wait(timeout=15)
    p_crash.join(timeout=15)
    assert p_crash.exitcode == 97

    # Intermediate state: provider_repos is CREATED (gen=1), lease still held, 0 remote branches.
    with open(state_path, "rb") as fh:
        mid_github: FakeGitHubClient = pickle.load(fh)
    assert len(mid_github.repos) == 1
    repo_full_name = next(iter(mid_github.repos))
    assert mid_github.list_branches(repo_full_name) == []
    with closing(connect(db_path)) as mid_conn:
        prov_mid = BenchmarkProvisioner(mid_conn, mid_github)
        mid_repo = prov_mid.get_repo_for_attempt(attempt.attempt_id)
        assert mid_repo is not None and mid_repo.lifecycle_state == RepoLifecycleState.CREATED
        assert prov_mid.get_pr_for_attempt(attempt.attempt_id) is None
        mid_lease = prov_mid.get_provisioning_lease(attempt.attempt_id)
        assert mid_lease is not None and mid_lease.generation == 1

    # Second spawned process recovers after TTL expiry without duplicating repo/branches/PR.
    p_recover = ctx.Process(
        target=_mp_recover_with_clock_worker,
        args=(
            str(db_path),
            str(state_path),
            state_lock,
            attempt.attempt_id,
            "test-owner",
            "proc-recover-main",
            90.0,
            result_queue,
            str(op_log_path),
        ),
    )
    p_recover.start()
    p_recover.join(timeout=30)
    assert p_recover.exitcode == 0
    rec_res = result_queue.get(timeout=5)
    assert rec_res[0] == "ok" and rec_res[3] == 1

    ops = op_log_path.read_text(encoding="utf-8").splitlines()
    assert sum(1 for line in ops if ":create_private_repo:" in line) == 1
    assert sum(1 for line in ops if ":push_ref:main" in line) == 1
    assert sum(1 for line in ops if ":create_pull_request:" in line) == 1

    with open(state_path, "rb") as fh:
        final_github: FakeGitHubClient = pickle.load(fh)
    assert len(final_github.repos) == 1
    assert len(final_github.list_branches(repo_full_name)) == 2
    assert len(final_github.list_pull_requests(repo_full_name)) == 1
    with closing(connect(db_path)) as check_conn:
        prov_end = BenchmarkProvisioner(check_conn, final_github)
        end_repo = prov_end.get_repo_for_attempt(attempt.attempt_id)
        end_pr = prov_end.get_pr_for_attempt(attempt.attempt_id)
        assert end_repo is not None and end_repo.lifecycle_state == RepoLifecycleState.PR_OPENED
        assert end_pr is not None and end_pr.pr_state == PRState.PR_OPENED
        assert check_conn.execute(
            "SELECT lease_generation FROM provider_repos WHERE attempt_id = ?",
            (attempt.attempt_id,),
        ).fetchone()[0] == 2
        assert prov_end.get_provisioning_lease(attempt.attempt_id) is None


def test_multiprocess_crash_after_branch_push_before_pr_record_recovers(
    tmp_path: Path,
) -> None:
    ctx = multiprocessing.get_context("spawn")
    db_path = tmp_path / "mp_crash_branch.sqlite"
    state_path = tmp_path / "mp_crash_branch.pkl"
    op_log_path = tmp_path / "mp_crash_branch_ops.log"

    github = FakeGitHubClient(default_owner="test-owner")
    github.granted_apps_by_default.add("greptile-bot")
    with open(state_path, "wb") as fh:
        pickle.dump(github, fh)

    with closing(initialize_database(db_path)) as conn:
        repo = BenchmarkRepository(conn)
        run = repo.create_run(config={"batch": "crash-after-branch"})
        repo.register_provider(
            provider_id="greptile",
            name="Greptile",
            config={"app_slug": "greptile-bot"},
        )
        repo.register_case_fixture(load_case_fixture("02"))
        attempt = repo.create_attempt(run_id=run.run_id, provider_id="greptile", case_id="02")

    state_lock = ctx.Lock()
    entered_event = ctx.Event()
    result_queue = ctx.Queue()

    p_crash = ctx.Process(
        target=_mp_crash_provision_worker,
        args=(
            str(db_path),
            str(state_path),
            state_lock,
            attempt.attempt_id,
            "test-owner",
            "proc-crash-branch",
            30.0,
            entered_event,
            "after_push_branch",
            str(op_log_path),
        ),
    )
    p_crash.start()
    assert entered_event.wait(timeout=15)
    p_crash.join(timeout=15)
    assert p_crash.exitcode == 98

    # Intermediate state: SEEDED repo, main + case branch pushed remotely, 0 provisioned_prs rows, 0 PRs.
    with open(state_path, "rb") as fh:
        mid_github: FakeGitHubClient = pickle.load(fh)
    assert len(mid_github.repos) == 1
    repo_full_name = next(iter(mid_github.repos))
    assert len(mid_github.list_branches(repo_full_name)) == 2
    assert mid_github.list_pull_requests(repo_full_name) == []
    with closing(connect(db_path)) as mid_conn:
        prov_mid = BenchmarkProvisioner(mid_conn, mid_github)
        mid_repo = prov_mid.get_repo_for_attempt(attempt.attempt_id)
        assert mid_repo is not None and mid_repo.lifecycle_state == RepoLifecycleState.SEEDED
        assert prov_mid.get_pr_for_attempt(attempt.attempt_id) is None

    # Recovery process adopts existing remote branch without re-pushing or duplicating PRs.
    p_recover = ctx.Process(
        target=_mp_recover_with_clock_worker,
        args=(
            str(db_path),
            str(state_path),
            state_lock,
            attempt.attempt_id,
            "test-owner",
            "proc-recover-branch",
            90.0,
            result_queue,
            str(op_log_path),
        ),
    )
    p_recover.start()
    p_recover.join(timeout=30)
    assert p_recover.exitcode == 0
    rec_res = result_queue.get(timeout=5)
    assert rec_res[0] == "ok" and rec_res[3] == 1

    ops = op_log_path.read_text(encoding="utf-8").splitlines()
    assert not any(line.startswith("proc-recover-branch:create_private_repo:") for line in ops)
    assert not any(line.startswith("proc-recover-branch:push_ref:") for line in ops)
    assert sum(1 for line in ops if ":push_ref:" in line) == 2
    assert sum(1 for line in ops if ":create_pull_request:" in line) == 1

    with open(state_path, "rb") as fh:
        final_github: FakeGitHubClient = pickle.load(fh)
    assert len(final_github.repos) == 1
    assert len(final_github.list_branches(repo_full_name)) == 2
    assert len(final_github.list_pull_requests(repo_full_name)) == 1
    with closing(connect(db_path)) as check_conn:
        prov_end = BenchmarkProvisioner(check_conn, final_github)
        end_repo = prov_end.get_repo_for_attempt(attempt.attempt_id)
        end_pr = prov_end.get_pr_for_attempt(attempt.attempt_id)
        assert end_repo is not None and end_repo.lifecycle_state == RepoLifecycleState.PR_OPENED
        assert end_pr is not None and end_pr.pr_state == PRState.PR_OPENED
        assert check_conn.execute(
            "SELECT COUNT(*) FROM provisioned_prs WHERE attempt_id = ?",
            (attempt.attempt_id,),
        ).fetchone()[0] == 1
        assert prov_end.get_provisioning_lease(attempt.attempt_id) is None
