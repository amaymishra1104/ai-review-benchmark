"""Exact source, recursive Git tree, patch, and PR content equivalence verification."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import sqlite3
import subprocess
import uuid

from benchmark.cases import LoadedCaseFixture
from benchmark.db import transaction, utc_now_iso
from benchmark.errors import ConflictError, DatabaseError, ValidationError
from benchmark.fingerprint import canonical_json, sha256_hex
from benchmark.github_client import GitHubClient, GitTree, GitTreeEntry
from benchmark.models import ContextMode, EquivalenceRecord


DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[1]

PINNED_PILOT_BASE_REF = "refs/remotes/upstream/pilot/base"
PINNED_PILOT_BASE_COMMIT = "9b5ac64ab0d3ba414c5edec1e64fcdf8b3b19a1a"
PINNED_PILOT_CASE_COMMITS: dict[str, str] = {
    "01": "b42257746fa78caad922340082a2a27ed00cdeb8",
    "02": "9d551b83dc3a9b0c30868859ea97feef934e7b9b",
    "03": "6cca1e909a083c5a7f3fefc60ba637c2c84c411c",
    "04": "420baea889887b127f1c87d99f728e40f7664996",
    "05": "1f6f2a4d891c1481ae09c816fac4edcf361c45f1",
    "06": "fcb0c2a94196532d3d49af8d99d731474b00c1c2",
    "07": "68ef658388c5cc9ec890d030918fb6a0b36ea369",
    "08": "f869d7c350ead2a39bbb37b1e5b24aa4cbaa790a",
}

EXPECTED_CLEAN_ROOM_DIRS: tuple[str, ...] = ("migrations",)
EXPECTED_CLEAN_ROOM_FILES: tuple[str, ...] = (
    "README.md",
    "console.py",
    "migrations/001_initial.sql",
    "reports.py",
)
EXPECTED_BLOB_MODE = "100644"
EXPECTED_DIR_MODE = "040000"
SHARED_EVIDENCE_CASES: frozenset[str] = frozenset({"04", "05", "06"})


@dataclass(frozen=True)
class LocalGitSnapshot:
    """Resolved local Git commit, recursive tree, blobs, and diff against base."""

    commit_sha: str
    tree_sha: str
    entries: tuple[GitTreeEntry, ...]
    blobs: dict[str, bytes]


def _git_bytes(repo_root: Path, *args: str) -> bytes:
    try:
        return subprocess.check_output(["git", "-C", str(repo_root), *args])
    except subprocess.CalledProcessError as error:
        raise ValidationError(f"Git command failed for {' '.join(args)!r}: {error}") from error


def _git_text(repo_root: Path, *args: str) -> str:
    return _git_bytes(repo_root, *args).decode("utf-8")


def git_blob_sha1(content: bytes) -> str:
    """Compute the standard Git object SHA-1 for a raw blob payload."""
    header = f"blob {len(content)}\0".encode("ascii")
    return hashlib.sha1(header + content).hexdigest()


def inspect_local_snapshot(repo_root: Path, ref: str) -> LocalGitSnapshot:
    """Inspect a local Git commit ref, its recursive tree entries, and blob payloads."""
    commit_sha = _git_text(repo_root, "rev-parse", "--verify", f"{ref}^{{commit}}").strip()
    tree_sha = _git_text(repo_root, "rev-parse", "--verify", f"{commit_sha}^{{tree}}").strip()
    raw_tree = _git_text(repo_root, "ls-tree", "-r", "-t", "--full-tree", commit_sha)

    entries: list[GitTreeEntry] = []
    blobs: dict[str, bytes] = {}
    for line in raw_tree.splitlines():
        if not line.strip():
            continue
        meta, path = line.split("\t", 1)
        mode, obj_type, sha = meta.split(" ", 2)
        if obj_type == "blob":
            blob_bytes = _git_bytes(repo_root, "cat-file", "blob", sha)
            blobs[sha] = blob_bytes
            size: int | None = len(blob_bytes)
        else:
            size = None
        entries.append(
            GitTreeEntry(path=path, mode=mode, entry_type=obj_type, sha=sha, size=size)
        )
    entries.sort(key=lambda entry: (entry.path, entry.entry_type))
    return LocalGitSnapshot(
        commit_sha=commit_sha,
        tree_sha=tree_sha,
        entries=tuple(entries),
        blobs=blobs,
    )


def canonicalize_unified_diff(diff_text: str) -> str:
    """Normalize unified diff formatting (-p0 vs -p1 and CRLF) for comparison."""
    lines = diff_text.replace("\r\n", "\n").splitlines()
    normalized: list[str] = []
    for line in lines:
        if line.startswith("index "):
            continue
        if line.startswith("diff --git "):
            parts = line.split(" ", 3)
            if len(parts) == 4:
                left = parts[2][2:] if parts[2].startswith("a/") else parts[2]
                right = parts[3][2:] if parts[3].startswith("b/") else parts[3]
                normalized.append(f"diff --git {left} {right}")
                continue
        if line.startswith("--- a/"):
            normalized.append("--- " + line[6:])
            continue
        if line.startswith("+++ b/"):
            normalized.append("+++ " + line[6:])
            continue
        normalized.append(line)
    # Strip trailing empty lines for consistent comparison across patch files and git diff.
    while normalized and normalized[-1] == "":
        normalized.pop()
    return "\n".join(normalized) + ("\n" if normalized else "")


def _tree_manifest_sha256(
    entries: Sequence[GitTreeEntry],
    blob_cache: Mapping[str, bytes],
) -> str:
    records = []
    for entry in sorted(entries, key=lambda e: (e.path, e.entry_type)):
        record: dict[str, Any] = {
            "path": entry.path,
            "mode": entry.mode,
            "type": entry.entry_type,
            "sha": entry.sha,
        }
        if entry.entry_type == "blob":
            blob_bytes = blob_cache[entry.sha]
            if git_blob_sha1(blob_bytes) != entry.sha:
                raise ValidationError(
                    f"Blob content for {entry.path!r} does not match Git object SHA {entry.sha}."
                )
            record["sha256"] = hashlib.sha256(blob_bytes).hexdigest()
        records.append(record)
    return sha256_hex(canonical_json(records))


def _verify_git_tree(
    tree: GitTree,
    *,
    expected_snapshot: LocalGitSnapshot,
    fetch_blob: Callable[[str], bytes],
    label: str,
    required_files: tuple[str, ...] | None = None,
    required_dirs: tuple[str, ...] | None = None,
) -> str:
    if tree.truncated:
        raise ValidationError(f"Git {label} tree response was truncated; refusing to verify.")
    if tree.sha != expected_snapshot.tree_sha:
        raise ValidationError(
            f"{label.title()} tree SHA mismatch: got {tree.sha}, expected {expected_snapshot.tree_sha}."
        )

    expected_blobs = {
        entry.path: entry for entry in expected_snapshot.entries if entry.entry_type == "blob"
    }
    expected_dirs = {
        entry.path: entry for entry in expected_snapshot.entries if entry.entry_type == "tree"
    }

    actual_blob_paths: list[str] = []
    actual_dir_paths: list[str] = []
    seen_keys: set[tuple[str, str]] = set()
    blob_cache: dict[str, bytes] = {}

    for entry in sorted(tree.entries, key=lambda e: (e.path, e.entry_type)):
        key = (entry.path, entry.entry_type)
        if key in seen_keys:
            raise ValidationError(f"Duplicate Git tree entry {entry.path!r} ({entry.entry_type}) in {label} tree.")
        seen_keys.add(key)

        if entry.entry_type == "tree":
            if entry.mode != EXPECTED_DIR_MODE:
                raise ValidationError(
                    f"Forbidden directory mode {entry.mode!r} for {entry.path!r}; expected {EXPECTED_DIR_MODE!r}."
                )
            expected_dir = expected_dirs.get(entry.path)
            if expected_dir is None:
                raise ValidationError(f"Unexpected directory {entry.path!r} in {label} tree.")
            if entry.sha != expected_dir.sha:
                raise ValidationError(
                    f"Directory tree SHA mismatch for {entry.path!r}: got {entry.sha}, expected {expected_dir.sha}."
                )
            actual_dir_paths.append(entry.path)
            continue

        if entry.entry_type != "blob":
            raise ValidationError(
                f"Forbidden non-blob Git entry {entry.path!r} (type={entry.entry_type!r}) in {label} tree."
            )
        if entry.mode != EXPECTED_BLOB_MODE:
            raise ValidationError(
                f"Forbidden file mode {entry.mode!r} for {entry.path!r}; expected {EXPECTED_BLOB_MODE!r}."
            )
        actual_blob_paths.append(entry.path)
        expected_entry = expected_blobs.get(entry.path)
        if expected_entry is None:
            raise ValidationError(f"Unexpected file {entry.path!r} in {label} tree.")
        if entry.sha != expected_entry.sha:
            raise ValidationError(
                f"Blob SHA mismatch for {entry.path!r}: got {entry.sha}, expected {expected_entry.sha}."
            )
        if entry.sha not in blob_cache:
            blob_cache[entry.sha] = fetch_blob(entry.sha)
        actual_bytes = blob_cache[entry.sha]
        expected_bytes = expected_snapshot.blobs[expected_entry.sha]
        if actual_bytes != expected_bytes:
            raise ValidationError(f"Blob content mismatch for {entry.path!r} in {label} tree.")

    if required_files is not None and tuple(actual_blob_paths) != required_files:
        missing = sorted(set(required_files) - set(actual_blob_paths))
        extra = sorted(set(actual_blob_paths) - set(required_files))
        raise ValidationError(
            f"{label.title()} tree files mismatch. Missing={missing}, Extra={extra}."
        )
    if tuple(actual_blob_paths) != tuple(sorted(expected_blobs)):
        raise ValidationError(f"{label.title()} tree paths do not match expected case tree.")

    if required_dirs is not None and tuple(actual_dir_paths) != required_dirs:
        missing_dirs = sorted(set(required_dirs) - set(actual_dir_paths))
        extra_dirs = sorted(set(actual_dir_paths) - set(required_dirs))
        raise ValidationError(
            f"{label.title()} directory entries mismatch. Missing={missing_dirs}, Extra={extra_dirs}."
        )
    if tuple(actual_dir_paths) != tuple(sorted(expected_dirs)):
        raise ValidationError(f"{label.title()} tree directories do not match expected tree.")

    return _tree_manifest_sha256(tree.entries, blob_cache)


def verify_clean_room_base_tree(
    tree: GitTree,
    *,
    expected_snapshot: LocalGitSnapshot,
    fetch_blob: Callable[[str], bytes],
) -> str:
    """Verify a base Git tree contains strictly the four clean-room baseline files and expected dirs."""
    return _verify_git_tree(
        tree,
        expected_snapshot=expected_snapshot,
        fetch_blob=fetch_blob,
        label="clean-room base",
        required_files=EXPECTED_CLEAN_ROOM_FILES,
        required_dirs=EXPECTED_CLEAN_ROOM_DIRS,
    )


def verify_head_tree(
    tree: GitTree,
    *,
    expected_snapshot: LocalGitSnapshot,
    fetch_blob: Callable[[str], bytes],
) -> str:
    """Verify a case head Git tree matches the expected recursive paths, directories, modes, and blobs."""
    return _verify_git_tree(
        tree,
        expected_snapshot=expected_snapshot,
        fetch_blob=fetch_blob,
        label="head",
    )


def build_pr_content(
    fixture: LoadedCaseFixture,
    context_mode: ContextMode,
    *,
    infrastructure_note: str | None = None,
) -> tuple[str, str]:
    """Construct standardized PR title and body for the given experimental context mode."""
    if context_mode == ContextMode.CODE_ONLY:
        if infrastructure_note is not None:
            raise ValidationError("code_only context mode does not accept deployment evidence.")
        return fixture.title, fixture.body

    if context_mode == ContextMode.SHARED_EVIDENCE:
        if fixture.case_id not in SHARED_EVIDENCE_CASES or fixture.evidence is None:
            raise ValidationError(
                f"shared_evidence mode is only valid for cases {sorted(SHARED_EVIDENCE_CASES)}, "
                f"got case {fixture.case_id!r}."
            )
        body = f"{fixture.body}\n\n## Deployment Evidence\n\n{fixture.evidence.strip()}"
        return fixture.title, body

    if context_mode == ContextMode.INFRASTRUCTURE_AWARE:
        if infrastructure_note:
            body = f"{fixture.body}\n\n## Infrastructure Context\n\n{infrastructure_note.strip()}"
            return fixture.title, body
        if fixture.evidence is not None:
            body = f"{fixture.body}\n\n## Deployment Evidence\n\n{fixture.evidence.strip()}"
            return fixture.title, body
        return fixture.title, fixture.body

    raise ValidationError(f"Unsupported context_mode: {context_mode!r}.")


def _row_to_equivalence_record(row: sqlite3.Row) -> EquivalenceRecord:
    return EquivalenceRecord(
        equivalence_id=row["equivalence_id"],
        attempt_id=row["attempt_id"],
        run_id=row["run_id"],
        case_id=row["case_id"],
        context_mode=ContextMode(row["context_mode"]),
        base_commit_sha=row["base_commit_sha"],
        head_commit_sha=row["head_commit_sha"],
        base_tree_sha=row["base_tree_sha"],
        head_tree_sha=row["head_tree_sha"],
        base_tree_manifest_sha256=row["base_tree_manifest_sha256"],
        head_tree_manifest_sha256=row["head_tree_manifest_sha256"],
        patch_sha256=row["patch_sha256"],
        changed_files=tuple(json.loads(row["changed_files_json"])),
        pr_title_sha256=row["pr_title_sha256"],
        pr_body_sha256=row["pr_body_sha256"],
        verified_at=row["verified_at"],
    )


def get_equivalence_record(conn: sqlite3.Connection, attempt_id: str) -> EquivalenceRecord | None:
    """Return the recorded equivalence manifest for an attempt, if any."""
    try:
        row = conn.execute(
            "SELECT * FROM pr_equivalence_records WHERE attempt_id = ?", (attempt_id,)
        ).fetchone()
    except sqlite3.Error as error:
        raise DatabaseError(f"Failed to read equivalence record: {error}") from error
    return _row_to_equivalence_record(row) if row is not None else None


def verify_and_record_equivalence(
    conn: sqlite3.Connection,
    github: GitHubClient,
    *,
    attempt_id: str,
    run_id: str,
    full_name: str,
    fixture: LoadedCaseFixture,
    context_mode: ContextMode,
    pr_title: str,
    pr_body: str,
    local_repo_root: Path = DEFAULT_REPO_ROOT,
    base_ref: str = PINNED_PILOT_BASE_REF,
    head_ref: str | None = None,
    expected_base_commit: str | None = PINNED_PILOT_BASE_COMMIT,
    expected_head_commit: str | None = None,
    lease_generation: int = 0,
    in_tx_lease_guard: Callable[[sqlite3.Connection], None] | None = None,
) -> EquivalenceRecord:
    """Verify clean-room base, head tree, patch SHA-256, PR content, and cohort parity."""
    if isinstance(lease_generation, bool) or lease_generation < 0:
        raise ValidationError(f"lease_generation must be non-negative, got {lease_generation!r}.")
    resolved_head_ref = head_ref or f"refs/remotes/upstream/pilot/{fixture.case_id}"
    resolved_expected_head = (
        expected_head_commit
        if expected_head_commit is not None
        else PINNED_PILOT_CASE_COMMITS.get(fixture.case_id)
    )

    base_snapshot = inspect_local_snapshot(local_repo_root, base_ref)
    if expected_base_commit is not None and base_snapshot.commit_sha != expected_base_commit:
        raise ValidationError(
            f"Base commit {base_snapshot.commit_sha} does not match pinned {expected_base_commit}."
        )

    head_snapshot = inspect_local_snapshot(local_repo_root, resolved_head_ref)
    if resolved_expected_head is not None and head_snapshot.commit_sha != resolved_expected_head:
        raise ValidationError(
            f"Head commit {head_snapshot.commit_sha} for case {fixture.case_id!r} "
            f"does not match pinned {resolved_expected_head}."
        )

    # Verify local tree snapshots themselves first.
    verify_clean_room_base_tree(
        GitTree(sha=base_snapshot.tree_sha, truncated=False, entries=base_snapshot.entries),
        expected_snapshot=base_snapshot,
        fetch_blob=lambda sha: base_snapshot.blobs[sha],
    )
    verify_head_tree(
        GitTree(sha=head_snapshot.tree_sha, truncated=False, entries=head_snapshot.entries),
        expected_snapshot=head_snapshot,
        fetch_blob=lambda sha: head_snapshot.blobs[sha],
    )

    # Verify remote GitHub commits, recursive trees, and blobs match local pinned refs.
    remote_base_commit = github.get_commit(full_name, base_snapshot.commit_sha)
    remote_base_tree = github.get_tree(full_name, remote_base_commit.tree_sha, recursive=True)
    base_manifest_sha256 = verify_clean_room_base_tree(
        remote_base_tree,
        expected_snapshot=base_snapshot,
        fetch_blob=lambda sha: github.get_blob(full_name, sha),
    )

    remote_head_commit = github.get_commit(full_name, head_snapshot.commit_sha)
    remote_head_tree = github.get_tree(full_name, remote_head_commit.tree_sha, recursive=True)
    head_manifest_sha256 = verify_head_tree(
        remote_head_tree,
        expected_snapshot=head_snapshot,
        fetch_blob=lambda sha: github.get_blob(full_name, sha),
    )

    # Verify patch equivalence against cases/<id>/change.patch.
    local_diff = _git_text(
        local_repo_root, "diff", "--no-color", base_snapshot.commit_sha, head_snapshot.commit_sha
    )
    canon_git_diff = canonicalize_unified_diff(local_diff)
    canon_fixture_patch = canonicalize_unified_diff(fixture.patch)
    if canon_git_diff != canon_fixture_patch:
        raise ValidationError(
            f"Case {fixture.case_id!r} patch mismatch between Git diff and change.patch."
        )
    patch_sha256 = sha256_hex(canon_git_diff)

    local_changed_files = tuple(
        sorted(
            f
            for f in _git_text(
                local_repo_root,
                "diff",
                "--name-only",
                base_snapshot.commit_sha,
                head_snapshot.commit_sha,
            ).splitlines()
            if f.strip()
        )
    )
    compare_res = github.compare_commits(
        full_name, base_snapshot.commit_sha, head_snapshot.commit_sha
    )
    if compare_res.changed_files != local_changed_files:
        raise ValidationError(
            f"Remote changed files {compare_res.changed_files} differ from local {local_changed_files}."
        )

    title_sha256 = sha256_hex(pr_title)
    body_sha256 = sha256_hex(pr_body)

    with transaction(conn):
        if in_tx_lease_guard is not None:
            in_tx_lease_guard(conn)
        existing = get_equivalence_record(conn, attempt_id)
        if existing is not None:
            mismatches: list[str] = []
            if existing.run_id != run_id:
                mismatches.append("run_id")
            if existing.case_id != fixture.case_id:
                mismatches.append("case_id")
            if existing.context_mode != context_mode:
                mismatches.append("context_mode")
            if existing.base_commit_sha != base_snapshot.commit_sha:
                mismatches.append("base_commit_sha")
            if existing.head_commit_sha != head_snapshot.commit_sha:
                mismatches.append("head_commit_sha")
            if existing.base_tree_sha != remote_base_commit.tree_sha:
                mismatches.append("base_tree_sha")
            if existing.head_tree_sha != remote_head_commit.tree_sha:
                mismatches.append("head_tree_sha")
            if existing.base_tree_manifest_sha256 != base_manifest_sha256:
                mismatches.append("base_tree_manifest_sha256")
            if existing.head_tree_manifest_sha256 != head_manifest_sha256:
                mismatches.append("head_tree_manifest_sha256")
            if existing.patch_sha256 != patch_sha256:
                mismatches.append("patch_sha256")
            if existing.changed_files != local_changed_files:
                mismatches.append("changed_files")
            if existing.pr_title_sha256 != title_sha256:
                mismatches.append("pr_title_sha256")
            if existing.pr_body_sha256 != body_sha256:
                mismatches.append("pr_body_sha256")
            if mismatches:
                raise ConflictError(
                    f"Existing equivalence record for attempt {attempt_id!r} conflicts with current "
                    f"parameters: {', '.join(mismatches)}."
                )
            return existing

        # Cohort parity check across providers in the same (run, case, context_mode).
        if context_mode in {ContextMode.CODE_ONLY, ContextMode.SHARED_EVIDENCE}:
            cohort_rows = conn.execute(
                """
                SELECT * FROM pr_equivalence_records
                WHERE run_id = ? AND case_id = ? AND context_mode = ?
                """,
                (run_id, fixture.case_id, context_mode.value),
            ).fetchall()
            for row in cohort_rows:
                peer = _row_to_equivalence_record(row)
                mismatches: list[str] = []
                if peer.base_commit_sha != base_snapshot.commit_sha:
                    mismatches.append("base_commit_sha")
                if peer.head_commit_sha != head_snapshot.commit_sha:
                    mismatches.append("head_commit_sha")
                if peer.base_tree_manifest_sha256 != base_manifest_sha256:
                    mismatches.append("base_tree_manifest_sha256")
                if peer.head_tree_manifest_sha256 != head_manifest_sha256:
                    mismatches.append("head_tree_manifest_sha256")
                if peer.patch_sha256 != patch_sha256:
                    mismatches.append("patch_sha256")
                if peer.changed_files != local_changed_files:
                    mismatches.append("changed_files")
                if peer.pr_title_sha256 != title_sha256:
                    mismatches.append("pr_title_sha256")
                if peer.pr_body_sha256 != body_sha256:
                    mismatches.append("pr_body_sha256")
                if mismatches:
                    raise ValidationError(
                        f"Cross-provider equivalence mismatch for case {fixture.case_id!r} "
                        f"({context_mode.value}): {', '.join(mismatches)} differ from attempt {peer.attempt_id!r}."
                    )

        eq_id = f"eq_{uuid.uuid4().hex}"
        now = utc_now_iso()
        conn.execute(
            """
            INSERT INTO pr_equivalence_records (
                equivalence_id, attempt_id, run_id, case_id, context_mode,
                base_commit_sha, head_commit_sha, base_tree_sha, head_tree_sha,
                base_tree_manifest_sha256, head_tree_manifest_sha256,
                patch_sha256, changed_files_json, pr_title_sha256, pr_body_sha256, verified_at,
                lease_generation
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                eq_id,
                attempt_id,
                run_id,
                fixture.case_id,
                context_mode.value,
                base_snapshot.commit_sha,
                head_snapshot.commit_sha,
                remote_base_commit.tree_sha,
                remote_head_commit.tree_sha,
                base_manifest_sha256,
                head_manifest_sha256,
                patch_sha256,
                canonical_json(list(local_changed_files)),
                title_sha256,
                body_sha256,
                now,
                lease_generation,
            ),
        )
        saved = get_equivalence_record(conn, attempt_id)
        assert saved is not None
        return saved
