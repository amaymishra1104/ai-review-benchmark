"""Tests for clean-room recursive Git tree, patch, and cohort equivalence verification."""

from contextlib import closing
import json
from pathlib import Path

import pytest

from benchmark.cases import load_case_fixture
from benchmark.db import initialize_database
from benchmark.equivalence import (
    EXPECTED_CLEAN_ROOM_DIRS,
    EXPECTED_CLEAN_ROOM_FILES,
    PINNED_PILOT_BASE_COMMIT,
    PINNED_PILOT_BASE_REF,
    build_pr_content,
    git_blob_sha1,
    inspect_local_snapshot,
    verify_and_record_equivalence,
    verify_clean_room_base_tree,
    verify_head_tree,
)
from benchmark.errors import ConflictError, ValidationError
from benchmark.github_client import (
    FakeGitHubClient,
    GitCommit,
    GitTree,
    GitTreeEntry,
    HttpResponse,
    RestGitHubClient,
)
from benchmark.models import ContextMode
from benchmark.repository import BenchmarkRepository


def _seed_clean_base_repo(github: FakeGitHubClient, owner: str, repo_name: str) -> str:
    repo = github.create_private_repo(repo_name)
    base = inspect_local_snapshot(Path(__file__).resolve().parents[1], PINNED_PILOT_BASE_REF)
    github.seed_repo_objects(
        repo.full_name,
        commit=GitCommit(sha=base.commit_sha, tree_sha=base.tree_sha, message="pilot/base"),
        tree=GitTree(sha=base.tree_sha, truncated=False, entries=base.entries),
        blobs=base.blobs,
        branch="main",
    )
    return repo.full_name


def test_clean_room_base_tree_accepts_exact_pilot_base() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    base = inspect_local_snapshot(repo_root, PINNED_PILOT_BASE_REF)
    assert base.commit_sha == PINNED_PILOT_BASE_COMMIT
    assert tuple(e.path for e in base.entries if e.entry_type == "blob") == EXPECTED_CLEAN_ROOM_FILES
    assert tuple(e.path for e in base.entries if e.entry_type == "tree") == EXPECTED_CLEAN_ROOM_DIRS

    digest = verify_clean_room_base_tree(
        GitTree(sha=base.tree_sha, truncated=False, entries=base.entries),
        expected_snapshot=base,
        fetch_blob=lambda sha: base.blobs[sha],
    )
    assert len(digest) == 64


def test_github_rest_tree_payload_with_migrations_directory_verifies_and_rejects_extra_dirs() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    base = inspect_local_snapshot(repo_root, PINNED_PILOT_BASE_REF)
    head = inspect_local_snapshot(repo_root, "refs/remotes/upstream/pilot/01")

    # Simulate exact GitHub REST API GET /git/trees/{sha}?recursive=1 payload including type="tree".
    rest_tree_payload = {
        "sha": base.tree_sha,
        "truncated": False,
        "tree": [
            {
                "path": e.path,
                "mode": e.mode,
                "type": e.entry_type,
                "sha": e.sha,
                **({"size": e.size} if e.size is not None else {}),
            }
            for e in base.entries
        ],
    }
    client = RestGitHubClient(
        token_provider=lambda: "tok",
        transport=lambda method, url, headers, body, timeout: HttpResponse(
            200, {}, json.dumps(rest_tree_payload).encode("utf-8")
        ),
    )
    fetched_tree = client.get_tree("owner/repo", base.tree_sha, recursive=True)
    assert any(e.entry_type == "tree" and e.path == "migrations" and e.mode == "040000" for e in fetched_tree.entries)

    digest = verify_clean_room_base_tree(
        fetched_tree,
        expected_snapshot=base,
        fetch_blob=lambda sha: base.blobs[sha],
    )
    assert len(digest) == 64
    assert len(
        verify_head_tree(
            GitTree(sha=head.tree_sha, truncated=False, entries=head.entries),
            expected_snapshot=head,
            fetch_blob=lambda sha: head.blobs[sha],
        )
    ) == 64

    # Unexpected nested directory entry must be rejected in both base and head trees.
    nested_dir = GitTreeEntry(path="migrations/nested", mode="040000", entry_type="tree", sha="a" * 40)
    with pytest.raises(ValidationError, match="Unexpected directory"):
        verify_clean_room_base_tree(
            GitTree(sha=base.tree_sha, truncated=False, entries=base.entries + (nested_dir,)),
            expected_snapshot=base,
            fetch_blob=lambda sha: base.blobs[sha],
        )
    with pytest.raises(ValidationError, match="Unexpected directory"):
        verify_head_tree(
            GitTree(sha=head.tree_sha, truncated=False, entries=head.entries + (nested_dir,)),
            expected_snapshot=head,
            fetch_blob=lambda sha: head.blobs[sha],
        )

    # Truncated recursive tree must fail closed.
    with pytest.raises(ValidationError, match="truncated"):
        verify_clean_room_base_tree(
            GitTree(sha=base.tree_sha, truncated=True, entries=base.entries),
            expected_snapshot=base,
            fetch_blob=lambda sha: base.blobs[sha],
        )


def test_clean_room_base_tree_rejects_unexpected_files_modes_symlinks_and_submodules() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    base = inspect_local_snapshot(repo_root, PINNED_PILOT_BASE_REF)

    # 1. Extra file (e.g. leaked answer key or .coderabbit.yaml)
    extra_blob = b"secret: answer"
    extra_sha = git_blob_sha1(extra_blob)
    extra_entries = base.entries + (
        GitTreeEntry(path="cases/01/evidence.md", mode="100644", entry_type="blob", sha=extra_sha),
    )
    with pytest.raises(ValidationError, match="Unexpected file"):
        verify_clean_room_base_tree(
            GitTree(sha=base.tree_sha, truncated=False, entries=extra_entries),
            expected_snapshot=base,
            fetch_blob=lambda sha: {**base.blobs, extra_sha: extra_blob}[sha],
        )

    # 2. Symlink mode 120000 on an existing path
    symlink_entries = tuple(
        GitTreeEntry(path=e.path, mode="120000" if e.path == "README.md" else e.mode, entry_type=e.entry_type, sha=e.sha)
        for e in base.entries
    )
    with pytest.raises(ValidationError, match="Forbidden file mode"):
        verify_clean_room_base_tree(
            GitTree(sha=base.tree_sha, truncated=False, entries=symlink_entries),
            expected_snapshot=base,
            fetch_blob=lambda sha: base.blobs[sha],
        )

    # 3. Submodule entry (type="commit", mode="160000")
    submodule_entries = base.entries + (
        GitTreeEntry(path="vendor", mode="160000", entry_type="commit", sha="deadbeef" * 5),
    )
    with pytest.raises(ValidationError, match="Forbidden non-blob"):
        verify_clean_room_base_tree(
            GitTree(sha=base.tree_sha, truncated=False, entries=submodule_entries),
            expected_snapshot=base,
            fetch_blob=lambda sha: base.blobs[sha],
        )

    # 4. Missing required file
    with pytest.raises(ValidationError, match="mismatch"):
        verify_clean_room_base_tree(
            GitTree(sha=base.tree_sha, truncated=False, entries=base.entries[:-1]),
            expected_snapshot=base,
            fetch_blob=lambda sha: base.blobs[sha],
        )


def test_shared_evidence_mode_restricted_to_cases_04_05_06() -> None:
    for disallowed in ("01", "02", "03", "07", "08"):
        fixture = load_case_fixture(disallowed)
        with pytest.raises(ValidationError, match="shared_evidence"):
            build_pr_content(fixture, ContextMode.SHARED_EVIDENCE)

    for allowed in ("04", "05", "06"):
        fixture = load_case_fixture(allowed)
        title, body = build_pr_content(fixture, ContextMode.SHARED_EVIDENCE)
        assert title == fixture.title
        assert "## Deployment Evidence" in body
        assert "sites" in body

    # code_only rejects deployment evidence
    title_only, body_only = build_pr_content(load_case_fixture("04"), ContextMode.CODE_ONLY)
    assert "## Deployment Evidence" not in body_only
    with pytest.raises(ValidationError, match="code_only"):
        build_pr_content(
            load_case_fixture("04"), ContextMode.CODE_ONLY, infrastructure_note="AWS note"
        )


def test_equivalence_rejects_patch_mismatch_and_pr_title_body_mismatch(
    tmp_path: Path,
) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    github = FakeGitHubClient()
    full_name = _seed_clean_base_repo(github, "test-owner", "repo-case01")
    github.push_ref(
        full_name,
        local_repo_root=repo_root,
        local_ref="refs/remotes/upstream/pilot/01",
        remote_branch="case-01",
        expected_commit="b42257746fa78caad922340082a2a27ed00cdeb8",
    )

    with closing(initialize_database(tmp_path / "eq.sqlite")) as conn:
        repo = BenchmarkRepository(conn)
        run = repo.create_run(config={"batch": "eq"})
        repo.register_provider(provider_id="coderabbit", name="CodeRabbit")
        repo.register_provider(provider_id="greptile", name="Greptile")
        fixture = load_case_fixture("01")
        repo.register_case_fixture(fixture)

        att_cr = repo.create_attempt(run_id=run.run_id, provider_id="coderabbit", case_id="01")
        att_gr = repo.create_attempt(run_id=run.run_id, provider_id="greptile", case_id="01")

        # Tampered fixture patch must be rejected.
        tampered_fixture = load_case_fixture("01")
        object.__setattr__(tampered_fixture, "patch", tampered_fixture.patch + "\n+# tampered\n")
        with pytest.raises(ValidationError, match="patch mismatch"):
            verify_and_record_equivalence(
                conn,
                github,
                attempt_id=att_cr.attempt_id,
                run_id=run.run_id,
                full_name=full_name,
                fixture=tampered_fixture,
                context_mode=ContextMode.CODE_ONLY,
                pr_title=fixture.title,
                pr_body=fixture.body,
            )

        # Record valid equivalence for provider 1.
        eq1 = verify_and_record_equivalence(
            conn,
            github,
            attempt_id=att_cr.attempt_id,
            run_id=run.run_id,
            full_name=full_name,
            fixture=fixture,
            context_mode=ContextMode.CODE_ONLY,
            pr_title=fixture.title,
            pr_body=fixture.body,
        )
        assert eq1.changed_files == ("reports.py",)

        # Provider 2 with altered PR title/body must be rejected for cohort equivalence mismatch!
        full_name_2 = _seed_clean_base_repo(github, "test-owner", "repo-case01-gr")
        github.push_ref(
            full_name_2,
            local_repo_root=repo_root,
            local_ref="refs/remotes/upstream/pilot/01",
            remote_branch="case-01",
            expected_commit="b42257746fa78caad922340082a2a27ed00cdeb8",
        )
        with pytest.raises(ValidationError, match="Cross-provider equivalence mismatch"):
            verify_and_record_equivalence(
                conn,
                github,
                attempt_id=att_gr.attempt_id,
                run_id=run.run_id,
                full_name=full_name_2,
                fixture=fixture,
                context_mode=ContextMode.CODE_ONLY,
                pr_title=fixture.title + " (modified)",
                pr_body=fixture.body,
            )

        # Re-recording same attempt_id with altered PR body/context_mode must raise ConflictError.
        with pytest.raises(ConflictError, match="conflicts with current parameters"):
            verify_and_record_equivalence(
                conn,
                github,
                attempt_id=att_cr.attempt_id,
                run_id=run.run_id,
                full_name=full_name,
                fixture=fixture,
                context_mode=ContextMode.CODE_ONLY,
                pr_title=fixture.title,
                pr_body=fixture.body + "\nTampered body",
            )

        # infrastructure_aware is tracked separately and does not conflict with code_only.
        eq_infra = verify_and_record_equivalence(
            conn,
            github,
            attempt_id=att_gr.attempt_id,
            run_id=run.run_id,
            full_name=full_name_2,
            fixture=fixture,
            context_mode=ContextMode.INFRASTRUCTURE_AWARE,
            pr_title=fixture.title,
            pr_body=fixture.body + "\n\n## Infrastructure Context\n\nLive AWS Lambda",
        )
        assert eq_infra.context_mode == ContextMode.INFRASTRUCTURE_AWARE
