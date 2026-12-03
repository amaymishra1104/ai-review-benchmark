"""Isolated per-attempt repository and PR provisioner with crash recovery."""

from collections.abc import Callable, Iterator, Mapping
from contextlib import closing, contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import re
import sqlite3
import threading
import time
from typing import Any
import uuid

from benchmark.cases import DEFAULT_CASES_DIR, load_case_fixture
from benchmark.db import connect, transaction, utc_now_iso
from benchmark.equivalence import (
    DEFAULT_REPO_ROOT,
    PINNED_PILOT_BASE_COMMIT,
    PINNED_PILOT_BASE_REF,
    PINNED_PILOT_CASE_COMMITS,
    build_pr_content,
    get_equivalence_record,
    inspect_local_snapshot,
    verify_and_record_equivalence,
    verify_clean_room_base_tree,
)
from benchmark.errors import (
    BenchmarkError,
    ConflictError,
    DatabaseError,
    InvalidStateTransitionError,
    NotFoundError,
    ValidationError,
)
from benchmark.fingerprint import assert_no_secrets, canonical_json, sha256_hex
from benchmark.github_client import GitHubClient, GitHubNotFoundError
from benchmark.models import (
    TERMINAL_REPO_LIFECYCLE_STATES,
    AttemptStatus,
    ContextMode,
    EquivalenceRecord,
    Provider,
    PRState,
    ProviderRepo,
    ProvisionedPR,
    ProvisioningLease,
    RepoLifecycleState,
    validate_pr_transition,
    validate_repo_transition,
)
from benchmark.repository import BenchmarkRepository


_logger = logging.getLogger(__name__)


def _validate_positive_float(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
        raise ValidationError(f"{name} must be positive, got {value!r}.")
    return float(value)


def _validate_generation(generation: int) -> int:
    if isinstance(generation, bool) or not isinstance(generation, int) or generation < 1:
        raise ValidationError(f"lease generation must be a positive integer, got {generation!r}.")
    return generation


def _validate_owner_id(owner_id: str) -> str:
    if not isinstance(owner_id, str) or not owner_id.strip():
        raise ValidationError("owner_id must be a non-empty string.")
    return owner_id.strip()


def _assert_lease_valid_in_conn(
    conn: sqlite3.Connection,
    *,
    attempt_id: str,
    owner_id: str,
    generation: int,
    now_epoch: float,
) -> ProvisioningLease:
    try:
        row = conn.execute(
            "SELECT * FROM provisioning_leases WHERE attempt_id = ?",
            (attempt_id,),
        ).fetchone()
    except sqlite3.Error as error:
        raise DatabaseError(f"Failed to query provisioning_leases: {error}") from error
    if row is None:
        raise ConflictError(
            f"Provisioning lease lost for attempt {attempt_id!r} (owner={owner_id!r}, "
            f"generation={generation}): no active lease exists."
        )
    if row["lease_owner_id"] != owner_id:
        raise ConflictError(
            f"Provisioning lease superseded for attempt {attempt_id!r}: held by "
            f"{row['lease_owner_id']!r} (generation={row['generation']}), "
            f"not {owner_id!r} (generation={generation})."
        )
    if int(row["generation"]) != generation:
        raise ConflictError(
            f"Provisioning lease superseded for attempt {attempt_id!r}: current "
            f"generation is {row['generation']}, stale generation is {generation}."
        )
    if float(row["expires_at_epoch"]) <= now_epoch:
        raise ConflictError(
            f"Provisioning lease expired for attempt {attempt_id!r} (owner={owner_id!r}, "
            f"generation={generation}) at {row['expires_at']}."
        )
    return _row_to_lease(row)


def _renew_lease_in_conn(
    conn: sqlite3.Connection,
    *,
    attempt_id: str,
    owner_id: str,
    generation: int,
    ttl_seconds: float,
    now_epoch: float,
) -> ProvisioningLease:
    ttl = _validate_positive_float(ttl_seconds, "lease_ttl_seconds")
    resolved_owner = _validate_owner_id(owner_id)
    resolved_gen = _validate_generation(generation)
    new_expires_epoch = now_epoch + ttl
    new_expires_iso = _epoch_to_iso(new_expires_epoch)

    with transaction(conn):
        _assert_lease_valid_in_conn(
            conn,
            attempt_id=attempt_id,
            owner_id=resolved_owner,
            generation=resolved_gen,
            now_epoch=now_epoch,
        )
        cursor = conn.execute(
            """
            UPDATE provisioning_leases
            SET expires_at = ?, expires_at_epoch = ?
            WHERE attempt_id = ? AND lease_owner_id = ? AND generation = ?
              AND expires_at_epoch > ?
            """,
            (
                new_expires_iso,
                new_expires_epoch,
                attempt_id,
                resolved_owner,
                resolved_gen,
                now_epoch,
            ),
        )
        if cursor.rowcount != 1:
            raise ConflictError(
                f"Failed to renew provisioning lease for attempt {attempt_id!r} "
                f"(owner={resolved_owner!r}, generation={resolved_gen})."
            )
        updated = conn.execute(
            "SELECT * FROM provisioning_leases WHERE attempt_id = ?",
            (attempt_id,),
        ).fetchone()
    assert updated is not None
    return _row_to_lease(updated)


class _LeaseHeartbeat:
    """Background lease-renewal thread using a dedicated SQLite connection."""

    def __init__(
        self,
        *,
        db_file: str,
        lease: ProvisioningLease,
        ttl_seconds: float,
        interval_seconds: float,
        clock_fn: Callable[[], float],
    ) -> None:
        self._db_file = db_file
        self._lease = lease
        self._ttl_seconds = ttl_seconds
        self._interval_seconds = interval_seconds
        self._clock = clock_fn
        self._stop_event = threading.Event()
        self.lost_event = threading.Event()
        self._state_lock = threading.Lock()
        self._failure_error: BaseException | None = None
        self._renewals = 0
        self._thread: threading.Thread | None = None

    @property
    def failure_error(self) -> BaseException | None:
        with self._state_lock:
            return self._failure_error

    def start(self) -> None:
        if not self._db_file:
            return
        self._thread = threading.Thread(
            target=self._run,
            name=f"lease-hb-{self._lease.attempt_id[:12]}",
            daemon=True,
        )
        self._thread.start()

    def _mark_lost(self, exc: BaseException) -> None:
        with self._state_lock:
            if self._failure_error is None:
                self._failure_error = exc
        self.lost_event.set()

    def _run(self) -> None:
        try:
            with closing(connect(self._db_file)) as hb_conn:
                while not self._stop_event.wait(self._interval_seconds):
                    try:
                        renewed = _renew_lease_in_conn(
                            hb_conn,
                            attempt_id=self._lease.attempt_id,
                            owner_id=self._lease.lease_owner_id,
                            generation=self._lease.generation,
                            ttl_seconds=self._ttl_seconds,
                            now_epoch=float(self._clock()),
                        )
                    except BaseException as exc:
                        self._mark_lost(exc)
                        _logger.warning(
                            "Provisioning lease heartbeat failed for attempt=%s owner=%s generation=%d: %s",
                            self._lease.attempt_id,
                            self._lease.lease_owner_id,
                            self._lease.generation,
                            exc,
                        )
                        return
                    with self._state_lock:
                        self._lease = renewed
                        self._renewals += 1
        except BaseException as exc:
            self._mark_lost(exc)
            _logger.warning(
                "Provisioning lease heartbeat terminated unexpectedly for attempt=%s owner=%s generation=%d: %s",
                self._lease.attempt_id,
                self._lease.lease_owner_id,
                self._lease.generation,
                exc,
            )

    def raise_if_lost(self) -> None:
        if self.lost_event.is_set():
            err = self.failure_error
            raise ConflictError(
                f"Provisioning lease heartbeat lost ownership for attempt "
                f"{self._lease.attempt_id!r} (owner={self._lease.lease_owner_id!r}, "
                f"generation={self._lease.generation}): {err}"
            ) from err

    def stop_and_join(self, *, timeout: float = 5.0) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)
            if self._thread.is_alive():
                err = RuntimeError(
                    f"Provisioning lease heartbeat thread for {self._lease.attempt_id!r} "
                    "did not terminate cleanly."
                )
                self._mark_lost(err)
                raise DatabaseError(str(err)) from err


@dataclass(frozen=True)
class ProvisioningResult:
    """Outcome of provisioning or recovering an isolated repository and PR for an attempt."""

    repo: ProviderRepo
    pr: ProvisionedPR | None
    equivalence: EquivalenceRecord | None
    awaiting_app_access: bool


def _slug(value: str, *, max_len: int) -> str:
    cleaned = re.sub(r"[^a-z0-9-]+", "-", value.lower()).strip("-")
    cleaned = re.sub(r"-{2,}", "-", cleaned)
    return (cleaned or "x")[:max_len].strip("-")


def build_attempt_repo_name(
    *,
    run_id: str,
    provider_id: str,
    case_id: str,
    attempt_number: int,
    attempt_id: str,
) -> str:
    """Build a deterministic, collision-free repository name unique to one attempt_id."""
    run_hash = sha256_hex(run_id)[:6]
    att_hash = sha256_hex(attempt_id)[:6]
    prov = _slug(provider_id, max_len=24)
    case_slug = _slug(case_id, max_len=12)
    name = f"bench-{run_hash}-{prov}-c{case_slug}-a{attempt_number}-{att_hash}"
    return name[:100].rstrip("-")


def build_attempt_branch_name(
    *,
    run_id: str,
    case_id: str,
    attempt_number: int,
    attempt_id: str,
) -> str:
    """Build a deterministic branch name for an attempt PR."""
    run_hash = sha256_hex(run_id)[:8]
    att_hash = sha256_hex(attempt_id)[:6]
    case_slug = _slug(case_id, max_len=16)
    return f"bench/{run_hash}/case-{case_slug}-a{attempt_number}-{att_hash}"


def _row_to_repo(row: sqlite3.Row) -> ProviderRepo:
    return ProviderRepo(
        repo_id=row["repo_id"],
        attempt_id=row["attempt_id"],
        run_id=row["run_id"],
        provider_id=row["provider_id"],
        case_id=row["case_id"],
        context_mode=ContextMode(row["context_mode"]),
        owner=row["owner"],
        repo_name=row["repo_name"],
        full_name=row["full_name"],
        base_branch=row["base_branch"],
        base_commit=row["base_commit"],
        is_private=bool(row["is_private"]),
        lifecycle_state=RepoLifecycleState(row["lifecycle_state"]),
        created_at=row["created_at"],
        updated_at=row["updated_at"],
        metadata=json.loads(row["metadata_json"]),
    )


def _row_to_pr(row: sqlite3.Row) -> ProvisionedPR:
    return ProvisionedPR(
        pr_record_id=row["pr_record_id"],
        attempt_id=row["attempt_id"],
        repo_id=row["repo_id"],
        branch_name=row["branch_name"],
        base_commit=row["base_commit"],
        head_commit=row["head_commit"],
        pr_number=int(row["pr_number"]) if row["pr_number"] is not None else None,
        pr_url=row["pr_url"],
        pr_state=PRState(row["pr_state"]),
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )


def _row_to_lease(row: sqlite3.Row) -> ProvisioningLease:
    return ProvisioningLease(
        attempt_id=row["attempt_id"],
        lease_owner_id=row["lease_owner_id"],
        generation=int(row["generation"]),
        acquired_at=row["acquired_at"],
        expires_at=row["expires_at"],
        acquired_at_epoch=float(row["acquired_at_epoch"]),
        expires_at_epoch=float(row["expires_at_epoch"]),
    )


def _epoch_to_iso(epoch: float) -> str:
    return datetime.fromtimestamp(epoch, timezone.utc).isoformat().replace("+00:00", "Z")


class BenchmarkProvisioner:
    """Manages per-attempt clean-room GitHub repositories, PRs, recovery, and archival.

    Concurrency model:
    - Same-process threads targeting the same ``attempt_id`` are serialized via an
      in-process per-attempt ``RLock``.
    - Cross-process provisioning is enforced automatically at entry via an exclusive,
      TTL-bounded SQLite lease (``provisioning_leases``) with a monotonically increasing
      fencing ``generation`` (persisted across releases in ``provisioning_lease_counters``)
      acquired in a ``BEGIN IMMEDIATE`` transaction before any remote GitHub lookup or
      creation.
    - While provisioning runs against a file-backed SQLite database, a background
      heartbeat thread renews the active lease on a dedicated SQLite connection
      conditional on ``(attempt_id, owner_id, generation)``. If renewal fails or ownership
      is lost, subsequent remote mutations and SQLite state updates abort immediately.
    - Limitation: a fencing token cannot cancel an external GitHub HTTP or Git request
      that has already been transmitted before lease expiry/takeover. Deterministic
      per-attempt repository/branch naming, GitHub's unique repository and single-open-PR
      constraints, non-force expected-commit pushes, idempotent remote adoption, and
      fenced ``BEGIN IMMEDIATE`` database checks prevent duplicate benchmark resources or
      corrupted newer database state when a stale worker's in-flight request completes late.
    """

    DEFAULT_LEASE_TTL_SECONDS = 300.0
    DEFAULT_HEARTBEAT_INTERVAL_SECONDS = 60.0
    _attempt_locks_guard = threading.Lock()
    _attempt_locks: dict[tuple[str, str], threading.RLock] = {}

    def __init__(
        self,
        conn: sqlite3.Connection,
        github: GitHubClient,
        *,
        local_repo_root: Path = DEFAULT_REPO_ROOT,
        cases_dir: Path = DEFAULT_CASES_DIR,
        lease_ttl_seconds: float = DEFAULT_LEASE_TTL_SECONDS,
        heartbeat_interval_seconds: float | None = None,
        clock_fn: Callable[[], float] | None = None,
    ) -> None:
        ttl = _validate_positive_float(lease_ttl_seconds, "lease_ttl_seconds")
        explicit_interval = (
            _validate_positive_float(heartbeat_interval_seconds, "heartbeat_interval_seconds")
            if heartbeat_interval_seconds is not None
            else None
        )
        self._conn = conn
        self._github = github
        self._repo = BenchmarkRepository(conn)
        self._local_repo_root = local_repo_root
        self._cases_dir = cases_dir
        self._lease_ttl_seconds = ttl
        self._heartbeat_interval_seconds = explicit_interval
        self._clock: Callable[[], float] = clock_fn or time.time

    def _db_file_path(self) -> str:
        db_row = self._conn.execute("PRAGMA database_list").fetchone()
        return str(db_row["file"]) if db_row is not None and db_row["file"] else ""

    def _resolve_heartbeat_interval(
        self,
        *,
        ttl_seconds: float,
        explicit_interval: float | None,
    ) -> float:
        if explicit_interval is not None:
            return _validate_positive_float(explicit_interval, "heartbeat_interval_seconds")
        if self._heartbeat_interval_seconds is not None:
            return self._heartbeat_interval_seconds
        return min(self.DEFAULT_HEARTBEAT_INTERVAL_SECONDS, ttl_seconds / 3.0)

    @contextmanager
    def _attempt_lock(self, attempt_id: str) -> Iterator[None]:
        db_row = self._conn.execute("PRAGMA database_list").fetchone()
        db_file = str(db_row["file"]) if db_row is not None and db_row["file"] else ""
        db_key = os.path.normcase(os.path.abspath(db_file)) if db_file else f"mem:{id(self._conn)}"
        key = (db_key, attempt_id)
        with self._attempt_locks_guard:
            lock = self._attempt_locks.setdefault(key, threading.RLock())
        with lock:
            yield

    def get_provisioning_lease(self, attempt_id: str) -> ProvisioningLease | None:
        try:
            row = self._conn.execute(
                "SELECT * FROM provisioning_leases WHERE attempt_id = ?", (attempt_id,)
            ).fetchone()
        except sqlite3.Error as error:
            raise DatabaseError(f"Failed to query provisioning_leases: {error}") from error
        return _row_to_lease(row) if row is not None else None

    def acquire_provisioning_lease(
        self,
        attempt_id: str,
        *,
        owner_id: str | None = None,
        lease_ttl_seconds: float | None = None,
    ) -> ProvisioningLease:
        """Atomically acquire (or recover if expired) an exclusive cross-process lease."""
        ttl = (
            self._lease_ttl_seconds
            if lease_ttl_seconds is None
            else _validate_positive_float(lease_ttl_seconds, "lease_ttl_seconds")
        )
        resolved_owner = (
            owner_id.strip()
            if owner_id is not None and owner_id.strip()
            else f"pid-{os.getpid()}-tid-{threading.get_ident()}-{uuid.uuid4().hex}"
        )
        if owner_id is not None and not owner_id.strip():
            raise ValidationError("lease owner_id must be a non-empty string.")

        now_epoch = float(self._clock())
        expires_epoch = now_epoch + ttl
        acquired_iso = _epoch_to_iso(now_epoch)
        expires_iso = _epoch_to_iso(expires_epoch)

        with transaction(self._conn):
            self._repo.get_attempt(attempt_id)
            existing = self._conn.execute(
                "SELECT * FROM provisioning_leases WHERE attempt_id = ?", (attempt_id,)
            ).fetchone()
            if existing is not None and float(existing["expires_at_epoch"]) > now_epoch:
                raise ConflictError(
                    f"Attempt {attempt_id!r} already has an active provisioning lease held by "
                    f"{existing['lease_owner_id']!r} (generation={existing['generation']}) "
                    f"until {existing['expires_at']}."
                )

            counter_row = self._conn.execute(
                "SELECT last_generation FROM provisioning_lease_counters WHERE attempt_id = ?",
                (attempt_id,),
            ).fetchone()
            prev_generation = max(
                int(counter_row["last_generation"]) if counter_row is not None else 0,
                int(existing["generation"]) if existing is not None else 0,
            )
            new_generation = prev_generation + 1
            self._conn.execute(
                """
                INSERT INTO provisioning_lease_counters (attempt_id, last_generation)
                VALUES (?, ?)
                ON CONFLICT(attempt_id) DO UPDATE SET last_generation = excluded.last_generation
                """,
                (attempt_id, new_generation),
            )

            if existing is None:
                self._conn.execute(
                    """
                    INSERT INTO provisioning_leases (
                        attempt_id, lease_owner_id, generation, acquired_at, expires_at,
                        acquired_at_epoch, expires_at_epoch
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        attempt_id,
                        resolved_owner,
                        new_generation,
                        acquired_iso,
                        expires_iso,
                        now_epoch,
                        expires_epoch,
                    ),
                )
            else:
                cursor = self._conn.execute(
                    """
                    UPDATE provisioning_leases
                    SET lease_owner_id = ?, generation = ?, acquired_at = ?, expires_at = ?,
                        acquired_at_epoch = ?, expires_at_epoch = ?
                    WHERE attempt_id = ? AND expires_at_epoch <= ? AND generation = ?
                    """,
                    (
                        resolved_owner,
                        new_generation,
                        acquired_iso,
                        expires_iso,
                        now_epoch,
                        expires_epoch,
                        attempt_id,
                        now_epoch,
                        int(existing["generation"]),
                    ),
                )
                if cursor.rowcount != 1:
                    raise ConflictError(
                        f"Attempt {attempt_id!r} provisioning lease was concurrently claimed."
                    )
        lease = self.get_provisioning_lease(attempt_id)
        assert lease is not None
        return lease

    def renew_provisioning_lease(
        self,
        attempt_id: str,
        *,
        owner_id: str,
        generation: int,
        lease_ttl_seconds: float | None = None,
    ) -> ProvisioningLease:
        """Conditionally extend lease expiry while preserving its fencing generation."""
        ttl = (
            self._lease_ttl_seconds
            if lease_ttl_seconds is None
            else _validate_positive_float(lease_ttl_seconds, "lease_ttl_seconds")
        )
        return _renew_lease_in_conn(
            self._conn,
            attempt_id=attempt_id,
            owner_id=owner_id,
            generation=generation,
            ttl_seconds=ttl,
            now_epoch=float(self._clock()),
        )

    def assert_provisioning_lease_valid(
        self,
        attempt_id: str,
        *,
        owner_id: str,
        generation: int,
    ) -> ProvisioningLease:
        """Verify that ``attempt_id`` still has a live lease for ``owner_id`` at ``generation``."""
        resolved_owner = _validate_owner_id(owner_id)
        resolved_gen = _validate_generation(generation)
        return _assert_lease_valid_in_conn(
            self._conn,
            attempt_id=attempt_id,
            owner_id=resolved_owner,
            generation=resolved_gen,
            now_epoch=float(self._clock()),
        )

    def _require_active_ownership(
        self,
        lease: ProvisioningLease,
        heartbeat: _LeaseHeartbeat | None = None,
        *,
        conn: sqlite3.Connection | None = None,
    ) -> ProvisioningLease:
        if heartbeat is not None:
            heartbeat.raise_if_lost()
        return _assert_lease_valid_in_conn(
            conn or self._conn,
            attempt_id=lease.attempt_id,
            owner_id=lease.lease_owner_id,
            generation=lease.generation,
            now_epoch=float(self._clock()),
        )

    def release_provisioning_lease(
        self,
        attempt_id: str,
        *,
        owner_id: str,
        generation: int,
        missing_ok: bool = False,
    ) -> bool:
        """Release a provisioning lease only if held by ``owner_id`` at ``generation``."""
        resolved_owner = _validate_owner_id(owner_id)
        resolved_gen = _validate_generation(generation)
        with transaction(self._conn):
            existing = self._conn.execute(
                "SELECT lease_owner_id, generation FROM provisioning_leases WHERE attempt_id = ?",
                (attempt_id,),
            ).fetchone()
            if existing is None:
                if missing_ok:
                    return False
                raise NotFoundError(f"No provisioning lease found for attempt {attempt_id!r}.")
            if existing["lease_owner_id"] != resolved_owner or int(existing["generation"]) != resolved_gen:
                raise ConflictError(
                    f"Cannot release provisioning lease for {attempt_id!r}: held by "
                    f"{existing['lease_owner_id']!r} (generation={existing['generation']}), "
                    f"not {resolved_owner!r} (generation={resolved_gen})."
                )
            cursor = self._conn.execute(
                """
                DELETE FROM provisioning_leases
                WHERE attempt_id = ? AND lease_owner_id = ? AND generation = ?
                """,
                (attempt_id, resolved_owner, resolved_gen),
            )
            return cursor.rowcount == 1

    def get_repo_for_attempt(self, attempt_id: str) -> ProviderRepo | None:
        try:
            row = self._conn.execute(
                "SELECT * FROM provider_repos WHERE attempt_id = ?", (attempt_id,)
            ).fetchone()
        except sqlite3.Error as error:
            raise DatabaseError(f"Failed to query provider_repos: {error}") from error
        return _row_to_repo(row) if row is not None else None

    def get_pr_for_attempt(self, attempt_id: str) -> ProvisionedPR | None:
        try:
            row = self._conn.execute(
                "SELECT * FROM provisioned_prs WHERE attempt_id = ?", (attempt_id,)
            ).fetchone()
        except sqlite3.Error as error:
            raise DatabaseError(f"Failed to query provisioned_prs: {error}") from error
        return _row_to_pr(row) if row is not None else None

    def _mutate_provider_repo(
        self,
        repo_id: str,
        *,
        state: RepoLifecycleState | None = None,
        metadata_updates: Mapping[str, Any] | None = None,
        expected_lease: ProvisioningLease | None = None,
        heartbeat: _LeaseHeartbeat | None = None,
    ) -> ProviderRepo:
        if metadata_updates is not None:
            assert_no_secrets(dict(metadata_updates), path="provider_repo.metadata")
        with transaction(self._conn):
            if expected_lease is not None:
                self._require_active_ownership(expected_lease, heartbeat, conn=self._conn)
            row = self._conn.execute(
                "SELECT * FROM provider_repos WHERE repo_id = ?", (repo_id,)
            ).fetchone()
            if row is None:
                raise NotFoundError(f"Repository record not found: {repo_id!r}.")
            row_gen = int(row["lease_generation"])
            if expected_lease is not None and row_gen > expected_lease.generation:
                raise ConflictError(
                    f"Cannot update repository {repo_id!r} with stale generation "
                    f"{expected_lease.generation}: row is already at generation {row_gen}."
                )
            current_state = RepoLifecycleState(row["lifecycle_state"])
            target_state = state if state is not None else current_state
            if state is not None and current_state != state:
                validate_repo_transition(current_state, state)
            merged_meta = json.loads(row["metadata_json"])
            if metadata_updates:
                merged_meta.update(metadata_updates)
            target_gen = expected_lease.generation if expected_lease is not None else row_gen
            cursor = self._conn.execute(
                """
                UPDATE provider_repos
                SET lifecycle_state = ?, updated_at = ?, metadata_json = ?, lease_generation = ?
                WHERE repo_id = ? AND lease_generation <= ?
                """,
                (
                    target_state.value,
                    utc_now_iso(),
                    canonical_json(merged_meta),
                    target_gen,
                    repo_id,
                    target_gen,
                ),
            )
            if cursor.rowcount != 1:
                raise ConflictError(
                    f"Fenced update rejected for repository {repo_id!r} at generation {target_gen}."
                )
            updated_row = self._conn.execute(
                "SELECT * FROM provider_repos WHERE repo_id = ?", (repo_id,)
            ).fetchone()
        assert updated_row is not None
        return _row_to_repo(updated_row)

    def _update_repo_state(
        self,
        repo_id: str,
        state: RepoLifecycleState,
        *,
        metadata_updates: Mapping[str, Any] | None = None,
        expected_lease: ProvisioningLease | None = None,
        heartbeat: _LeaseHeartbeat | None = None,
    ) -> ProviderRepo:
        return self._mutate_provider_repo(
            repo_id,
            state=state,
            metadata_updates=metadata_updates,
            expected_lease=expected_lease,
            heartbeat=heartbeat,
        )

    def _record_repo_metadata(
        self,
        repo_id: str,
        metadata_updates: Mapping[str, Any],
        *,
        expected_lease: ProvisioningLease | None = None,
        heartbeat: _LeaseHeartbeat | None = None,
    ) -> ProviderRepo:
        return self._mutate_provider_repo(
            repo_id,
            state=None,
            metadata_updates=metadata_updates,
            expected_lease=expected_lease,
            heartbeat=heartbeat,
        )

    @staticmethod
    def _resolve_app_verification(
        provider: Provider,
        app_slug: str | None,
    ) -> tuple[str | None, dict[str, Any] | None]:
        raw_slug = app_slug if app_slug is not None else provider.config.get("app_slug")
        effective_slug = str(raw_slug).strip() if raw_slug is not None and str(raw_slug).strip() else None
        if effective_slug is not None:
            return effective_slug, None

        manual_mode = provider.config.get("app_access_mode") == "manual"
        manual_verified = provider.config.get("manual_app_access_verified") is True
        verified_by = str(provider.config.get("app_access_verified_by") or "").strip()
        if manual_mode and manual_verified and verified_by:
            return None, {
                "app_access_verification": {
                    "mode": "manual",
                    "verified_by": verified_by,
                }
            }

        raise ValidationError(
            f"Provider {provider.provider_id!r} requires either a configured non-empty 'app_slug' "
            "or explicit manual verification (app_access_mode='manual', "
            "manual_app_access_verified=True, app_access_verified_by='<operator>')."
        )

    def _ensure_attempt_repo(
        self,
        *,
        attempt_id: str,
        run_id: str,
        provider_id: str,
        case_id: str,
        attempt_number: int,
        context_mode: ContextMode,
        owner: str,
        base_commit: str,
        base_snapshot_tree_sha: str,
        base_snapshot: object,
        lease: ProvisioningLease,
        heartbeat: _LeaseHeartbeat | None = None,
    ) -> ProviderRepo:
        existing = self.get_repo_for_attempt(attempt_id)
        if existing is not None:
            mismatches: list[str] = []
            if existing.context_mode != context_mode:
                mismatches.append(f"context_mode ({existing.context_mode.value} != {context_mode.value})")
            if existing.owner.lower() != owner.lower():
                mismatches.append(f"owner ({existing.owner} != {owner})")
            if existing.base_commit != base_commit:
                mismatches.append(f"base_commit ({existing.base_commit} != {base_commit})")
            if mismatches:
                raise ConflictError(
                    f"Existing repository {existing.full_name!r} for attempt {attempt_id!r} "
                    f"conflicts with current parameters: {', '.join(mismatches)}."
                )
            return existing

        repo_name = build_attempt_repo_name(
            run_id=run_id,
            provider_id=provider_id,
            case_id=case_id,
            attempt_number=attempt_number,
            attempt_id=attempt_id,
        )
        full_name = f"{owner}/{repo_name}"

        # Rule C: Never reuse a repository already owned by a different attempt.
        try:
            conflict = self._conn.execute(
                "SELECT attempt_id FROM provider_repos WHERE full_name = ?", (full_name,)
            ).fetchone()
        except sqlite3.Error as error:
            raise DatabaseError(f"Failed to query provider_repos for {full_name!r}: {error}") from error
        if conflict is not None and conflict["attempt_id"] != attempt_id:
            raise ConflictError(
                f"Repository {full_name!r} already belongs to another attempt ({conflict['attempt_id']})."
            )

        # Rule A: Check remote GitHub before creating in case a prior run crashed pre-commit.
        adopted = False
        try:
            remote_repo = self._github.get_repo(owner, repo_name)
            if remote_repo.owner.lower() != owner.lower():
                raise ConflictError(
                    f"Existing remote repository {remote_repo.full_name!r} owner does not match {owner!r}."
                )
            if not remote_repo.private:
                raise ConflictError(
                    f"Existing remote repository {full_name!r} is public; refusing to adopt."
                )
            if remote_repo.archived:
                raise ConflictError(
                    f"Existing remote repository {full_name!r} is archived; refusing to adopt."
                )
            remote_prs = self._github.list_pull_requests(remote_repo.full_name, state="all")
            if remote_prs:
                raise ConflictError(
                    f"Existing remote repository {full_name!r} already has pull requests; refusing to adopt."
                )
            remote_branches = self._github.list_branches(remote_repo.full_name)
            unexpected_branches = sorted(b.name for b in remote_branches if b.name != "main")
            if unexpected_branches:
                raise ConflictError(
                    f"Existing remote repository {full_name!r} has unexpected branches "
                    f"{unexpected_branches}; refusing to adopt."
                )
            main_branches = [b for b in remote_branches if b.name == "main"]
            if main_branches:
                main_branch = main_branches[0]
                if main_branch.commit_sha != base_commit:
                    raise ConflictError(
                        f"Remote repository {full_name!r} has unexpected main commit "
                        f"{main_branch.commit_sha}, expected {base_commit}."
                    )
                remote_commit = self._github.get_commit(remote_repo.full_name, main_branch.commit_sha)
                remote_tree = self._github.get_tree(
                    remote_repo.full_name, remote_commit.tree_sha, recursive=True
                )
                verify_clean_room_base_tree(
                    remote_tree,
                    expected_snapshot=base_snapshot,  # type: ignore[arg-type]
                    fetch_blob=lambda sha: self._github.get_blob(remote_repo.full_name, sha),
                )
                initial_state = RepoLifecycleState.SEEDED
            else:
                initial_state = RepoLifecycleState.CREATED
            adopted = True
        except GitHubNotFoundError:
            self._require_active_ownership(lease, heartbeat)
            remote_repo = self._github.create_private_repo(
                repo_name,
                owner=owner,
                description=f"Isolated benchmark run={run_id} provider={provider_id} case={case_id} attempt={attempt_number}",
            )
            if not remote_repo.private:
                raise ConflictError(f"Created repository {full_name!r} is not private.")
            if (
                remote_repo.owner.lower() != owner.lower()
                or remote_repo.full_name.lower() != full_name.lower()
            ):
                raise ConflictError(
                    f"Created repository {remote_repo.full_name!r} does not match expected {full_name!r}."
                )
            initial_state = RepoLifecycleState.CREATED

        now = utc_now_iso()
        repo_id = f"repo_{uuid.uuid4().hex}"
        with transaction(self._conn):
            self._require_active_ownership(lease, heartbeat, conn=self._conn)
            # Re-check inside BEGIN IMMEDIATE transaction in case of race.
            recheck = self.get_repo_for_attempt(attempt_id)
            if recheck is not None:
                return recheck
            self._conn.execute(
                """
                INSERT INTO provider_repos (
                    repo_id, attempt_id, run_id, provider_id, case_id, context_mode,
                    owner, repo_name, full_name, base_branch, base_commit, is_private,
                    lifecycle_state, created_at, updated_at, metadata_json, lease_generation
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    repo_id,
                    attempt_id,
                    run_id,
                    provider_id,
                    case_id,
                    context_mode.value,
                    remote_repo.owner,
                    remote_repo.name,
                    remote_repo.full_name,
                    "main",
                    base_commit,
                    1,
                    initial_state.value,
                    now,
                    now,
                    canonical_json({"adopted": adopted, "expected_base_tree": base_snapshot_tree_sha}),
                    lease.generation,
                ),
            )
        saved = self.get_repo_for_attempt(attempt_id)
        assert saved is not None
        return saved

    def provision_attempt(
        self,
        attempt_id: str,
        *,
        owner: str,
        context_mode: ContextMode = ContextMode.CODE_ONLY,
        app_slug: str | None = None,
        base_ref: str = PINNED_PILOT_BASE_REF,
        head_ref: str | None = None,
        expected_base_commit: str | None = PINNED_PILOT_BASE_COMMIT,
        expected_head_commit: str | None = None,
        infrastructure_note: str | None = None,
        lease_owner_id: str | None = None,
        lease_ttl_seconds: float | None = None,
        heartbeat_interval_seconds: float | None = None,
    ) -> ProvisioningResult:
        """Provision or recover an isolated repository, branch, equivalence manifest, and PR."""
        ttl = (
            self._lease_ttl_seconds
            if lease_ttl_seconds is None
            else _validate_positive_float(lease_ttl_seconds, "lease_ttl_seconds")
        )
        interval = self._resolve_heartbeat_interval(
            ttl_seconds=ttl,
            explicit_interval=heartbeat_interval_seconds,
        )
        with self._attempt_lock(attempt_id):
            lease = self.acquire_provisioning_lease(
                attempt_id,
                owner_id=lease_owner_id,
                lease_ttl_seconds=ttl,
            )
            heartbeat = _LeaseHeartbeat(
                db_file=self._db_file_path(),
                lease=lease,
                ttl_seconds=ttl,
                interval_seconds=interval,
                clock_fn=self._clock,
            )
            heartbeat.start()
            primary_exc: BaseException | None = None
            try:
                result = self._provision_attempt_locked(
                    attempt_id,
                    owner=owner,
                    context_mode=context_mode,
                    app_slug=app_slug,
                    base_ref=base_ref,
                    head_ref=head_ref,
                    expected_base_commit=expected_base_commit,
                    expected_head_commit=expected_head_commit,
                    infrastructure_note=infrastructure_note,
                    lease=lease,
                    heartbeat=heartbeat,
                )
            except BaseException as exc:
                primary_exc = exc
                raise
            finally:
                try:
                    heartbeat.stop_and_join()
                except BaseException:
                    if primary_exc is None:
                        try:
                            self.release_provisioning_lease(
                                attempt_id,
                                owner_id=lease.lease_owner_id,
                                generation=lease.generation,
                                missing_ok=True,
                            )
                        except BenchmarkError:
                            pass
                        raise
                if primary_exc is not None:
                    try:
                        self.release_provisioning_lease(
                            attempt_id,
                            owner_id=lease.lease_owner_id,
                            generation=lease.generation,
                            missing_ok=True,
                        )
                    except BenchmarkError:
                        pass

            try:
                heartbeat.raise_if_lost()
            except BaseException:
                try:
                    self.release_provisioning_lease(
                        attempt_id,
                        owner_id=lease.lease_owner_id,
                        generation=lease.generation,
                        missing_ok=True,
                    )
                except BenchmarkError:
                    pass
                raise
            self.release_provisioning_lease(
                attempt_id,
                owner_id=lease.lease_owner_id,
                generation=lease.generation,
                missing_ok=False,
            )
            return result

    def _provision_attempt_locked(
        self,
        attempt_id: str,
        *,
        owner: str,
        context_mode: ContextMode,
        app_slug: str | None,
        base_ref: str,
        head_ref: str | None,
        expected_base_commit: str | None,
        expected_head_commit: str | None,
        infrastructure_note: str | None,
        lease: ProvisioningLease,
        heartbeat: _LeaseHeartbeat | None = None,
    ) -> ProvisioningResult:
        attempt = self._repo.get_attempt(attempt_id)
        if attempt.status not in {AttemptStatus.PENDING, AttemptStatus.RUNNING}:
            raise ValidationError(
                f"Cannot provision attempt {attempt_id!r} in status {attempt.status.value!r}."
            )
        provider = self._repo.get_provider(attempt.provider_id)
        effective_slug, manual_audit_meta = self._resolve_app_verification(provider, app_slug)
        fixture = load_case_fixture(attempt.case_id, cases_dir=self._cases_dir)

        pr_title, pr_body = build_pr_content(
            fixture, context_mode, infrastructure_note=infrastructure_note
        )
        base_snapshot = inspect_local_snapshot(self._local_repo_root, base_ref)
        if expected_base_commit is not None and base_snapshot.commit_sha != expected_base_commit:
            raise ValidationError(
                f"Base ref {base_ref!r} resolved to {base_snapshot.commit_sha}, expected {expected_base_commit}."
            )

        resolved_head_ref = head_ref or f"refs/remotes/upstream/pilot/{fixture.case_id}"
        resolved_expected_head = (
            expected_head_commit
            if expected_head_commit is not None
            else PINNED_PILOT_CASE_COMMITS.get(fixture.case_id)
        )
        head_snapshot = inspect_local_snapshot(self._local_repo_root, resolved_head_ref)
        if resolved_expected_head is not None and head_snapshot.commit_sha != resolved_expected_head:
            raise ValidationError(
                f"Head ref {resolved_head_ref!r} resolved to {head_snapshot.commit_sha}, "
                f"expected {resolved_expected_head}."
            )

        repo_rec = self._ensure_attempt_repo(
            attempt_id=attempt.attempt_id,
            run_id=attempt.run_id,
            provider_id=attempt.provider_id,
            case_id=attempt.case_id,
            attempt_number=attempt.attempt_number,
            context_mode=context_mode,
            owner=owner,
            base_commit=base_snapshot.commit_sha,
            base_snapshot_tree_sha=base_snapshot.tree_sha,
            base_snapshot=base_snapshot,
            lease=lease,
            heartbeat=heartbeat,
        )

        if repo_rec.lifecycle_state in TERMINAL_REPO_LIFECYCLE_STATES:
            raise InvalidStateTransitionError(
                "provider_repo",
                repo_rec.lifecycle_state.value,
                RepoLifecycleState.PR_OPENED.value,
                f"Cannot provision repository {repo_rec.full_name!r} in terminal state "
                f"{repo_rec.lifecycle_state.value!r}.",
            )

        # Seed main if created.
        if repo_rec.lifecycle_state == RepoLifecycleState.CREATED:
            try:
                existing_main = self._github.get_branch(repo_rec.full_name, "main")
                if existing_main.commit_sha != base_snapshot.commit_sha:
                    raise ConflictError(
                        f"Remote repository {repo_rec.full_name!r} has unexpected main commit "
                        f"{existing_main.commit_sha}, expected {base_snapshot.commit_sha}."
                    )
            except GitHubNotFoundError:
                self._require_active_ownership(lease, heartbeat)
                self._github.push_ref(
                    repo_rec.full_name,
                    local_repo_root=self._local_repo_root,
                    local_ref=base_ref,
                    remote_branch="main",
                    expected_commit=base_snapshot.commit_sha,
                )
            remote_commit = self._github.get_commit(repo_rec.full_name, base_snapshot.commit_sha)
            remote_tree = self._github.get_tree(
                repo_rec.full_name, remote_commit.tree_sha, recursive=True
            )
            verify_clean_room_base_tree(
                remote_tree,
                expected_snapshot=base_snapshot,
                fetch_blob=lambda sha: self._github.get_blob(repo_rec.full_name, sha),
            )
            repo_rec = self._update_repo_state(
                repo_rec.repo_id,
                RepoLifecycleState.SEEDED,
                expected_lease=lease,
                heartbeat=heartbeat,
            )

        # Check Provider App authorization before pushing branch or opening PR.
        if effective_slug is None:
            if repo_rec.lifecycle_state == RepoLifecycleState.AWAITING_APP_ACCESS:
                raise ValidationError(
                    f"Repository {repo_rec.full_name!r} is awaiting_app_access and cannot resume "
                    "without app_slug verification."
                )
            if manual_audit_meta is not None:
                repo_rec = self._record_repo_metadata(
                    repo_rec.repo_id,
                    manual_audit_meta,
                    expected_lease=lease,
                    heartbeat=heartbeat,
                )
        else:
            self._require_active_ownership(lease, heartbeat)
            if not self._github.has_app_access(repo_rec.full_name, effective_slug):
                if repo_rec.lifecycle_state == RepoLifecycleState.PR_OPENED:
                    repo_rec = self._record_repo_metadata(
                        repo_rec.repo_id,
                        {
                            "app_access_issue": {
                                "status": "revoked",
                                "app_slug": effective_slug,
                                "detected_at": utc_now_iso(),
                            }
                        },
                        expected_lease=lease,
                        heartbeat=heartbeat,
                    )
                    return ProvisioningResult(
                        repo=repo_rec,
                        pr=self.get_pr_for_attempt(attempt.attempt_id),
                        equivalence=get_equivalence_record(self._conn, attempt.attempt_id),
                        awaiting_app_access=True,
                    )
                if repo_rec.lifecycle_state != RepoLifecycleState.AWAITING_APP_ACCESS:
                    repo_rec = self._update_repo_state(
                        repo_rec.repo_id,
                        RepoLifecycleState.AWAITING_APP_ACCESS,
                        expected_lease=lease,
                        heartbeat=heartbeat,
                    )
                return ProvisioningResult(
                    repo=repo_rec,
                    pr=self.get_pr_for_attempt(attempt.attempt_id),
                    equivalence=None,
                    awaiting_app_access=True,
                )
            if repo_rec.lifecycle_state == RepoLifecycleState.AWAITING_APP_ACCESS:
                repo_rec = self._update_repo_state(
                    repo_rec.repo_id,
                    RepoLifecycleState.SEEDED,
                    expected_lease=lease,
                    heartbeat=heartbeat,
                )

        # Push case head branch and record BRANCH_PUSHED state idempotently.
        branch_name = build_attempt_branch_name(
            run_id=attempt.run_id,
            case_id=attempt.case_id,
            attempt_number=attempt.attempt_number,
            attempt_id=attempt.attempt_id,
        )
        pr_rec = self.get_pr_for_attempt(attempt.attempt_id)
        if pr_rec is not None:
            pr_mismatches: list[str] = []
            if pr_rec.branch_name != branch_name:
                pr_mismatches.append("branch_name")
            if pr_rec.base_commit != base_snapshot.commit_sha:
                pr_mismatches.append("base_commit")
            if pr_rec.head_commit != head_snapshot.commit_sha:
                pr_mismatches.append("head_commit")
            if pr_mismatches:
                raise ConflictError(
                    f"Existing PR record {pr_rec.pr_record_id!r} for attempt {attempt_id!r} "
                    f"conflicts on: {', '.join(pr_mismatches)}."
                )
            if pr_rec.pr_state in {PRState.CLOSED, PRState.FAILED}:
                validate_pr_transition(pr_rec.pr_state, PRState.PR_OPENED)
            elif pr_rec.pr_state not in {PRState.PR_OPENED, PRState.TRIGGERED} or pr_rec.pr_number is None:
                validate_pr_transition(pr_rec.pr_state, PRState.PR_OPENED)
        else:
            try:
                remote_branch = self._github.get_branch(repo_rec.full_name, branch_name)
                if remote_branch.commit_sha != head_snapshot.commit_sha:
                    raise ConflictError(
                        f"Branch {branch_name!r} on {repo_rec.full_name!r} has commit "
                        f"{remote_branch.commit_sha}, expected {head_snapshot.commit_sha}."
                    )
            except GitHubNotFoundError:
                self._require_active_ownership(lease, heartbeat)
                self._github.push_ref(
                    repo_rec.full_name,
                    local_repo_root=self._local_repo_root,
                    local_ref=resolved_head_ref,
                    remote_branch=branch_name,
                    expected_commit=head_snapshot.commit_sha,
                )

            now = utc_now_iso()
            pr_record_id = f"pr_{uuid.uuid4().hex}"
            with transaction(self._conn):
                self._require_active_ownership(lease, heartbeat, conn=self._conn)
                if self.get_pr_for_attempt(attempt.attempt_id) is None:
                    self._conn.execute(
                        """
                        INSERT INTO provisioned_prs (
                            pr_record_id, attempt_id, repo_id, branch_name, base_commit,
                            head_commit, pr_number, pr_url, pr_state, created_at, updated_at,
                            lease_generation
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            pr_record_id,
                            attempt.attempt_id,
                            repo_rec.repo_id,
                            branch_name,
                            base_snapshot.commit_sha,
                            head_snapshot.commit_sha,
                            None,
                            None,
                            PRState.BRANCH_PUSHED.value,
                            now,
                            now,
                            lease.generation,
                        ),
                    )
            pr_rec = self.get_pr_for_attempt(attempt.attempt_id)
            assert pr_rec is not None

        # Confirm remote refs still point to the exact base and head commits before equivalence verification.
        remote_main_ref = self._github.get_branch(repo_rec.full_name, "main")
        if remote_main_ref.commit_sha != base_snapshot.commit_sha:
            raise ConflictError(
                f"Remote branch 'main' on {repo_rec.full_name!r} moved to "
                f"{remote_main_ref.commit_sha}, expected {base_snapshot.commit_sha}."
            )
        remote_head_ref = self._github.get_branch(repo_rec.full_name, pr_rec.branch_name)
        if remote_head_ref.commit_sha != head_snapshot.commit_sha:
            raise ConflictError(
                f"Remote branch {pr_rec.branch_name!r} on {repo_rec.full_name!r} moved to "
                f"{remote_head_ref.commit_sha}, expected {head_snapshot.commit_sha}."
            )

        # Pre-PR exact source & cohort equivalence gate.
        self._require_active_ownership(lease, heartbeat)
        eq_record = verify_and_record_equivalence(
            self._conn,
            self._github,
            attempt_id=attempt.attempt_id,
            run_id=attempt.run_id,
            full_name=repo_rec.full_name,
            fixture=fixture,
            context_mode=context_mode,
            pr_title=pr_title,
            pr_body=pr_body,
            local_repo_root=self._local_repo_root,
            base_ref=base_ref,
            head_ref=resolved_head_ref,
            expected_base_commit=expected_base_commit,
            expected_head_commit=expected_head_commit,
            lease_generation=lease.generation,
            in_tx_lease_guard=lambda tx_conn: self._require_active_ownership(
                lease, heartbeat, conn=tx_conn
            ),
        )

        # Rule B: Idempotent PR open / adoption for exact branch.
        if pr_rec.pr_state in {PRState.PR_OPENED, PRState.TRIGGERED} and pr_rec.pr_number is not None:
            return ProvisioningResult(
                repo=repo_rec,
                pr=pr_rec,
                equivalence=eq_record,
                awaiting_app_access=False,
            )

        validate_pr_transition(pr_rec.pr_state, PRState.PR_OPENED)
        existing_remote_pr = self._github.find_pr_by_head(repo_rec.full_name, pr_rec.branch_name)
        if existing_remote_pr is not None:
            if existing_remote_pr.head_sha != head_snapshot.commit_sha:
                raise ConflictError(
                    f"Existing PR #{existing_remote_pr.number} has head {existing_remote_pr.head_sha}, "
                    f"expected {head_snapshot.commit_sha}."
                )
            if existing_remote_pr.base_ref != "main":
                raise ConflictError(
                    f"Existing PR #{existing_remote_pr.number} targets base {existing_remote_pr.base_ref!r}, expected 'main'."
                )
            if existing_remote_pr.state != "open":
                raise ConflictError(
                    f"Existing PR #{existing_remote_pr.number} is in state {existing_remote_pr.state!r}, expected 'open'."
                )
            if existing_remote_pr.draft:
                raise ConflictError(
                    f"Existing PR #{existing_remote_pr.number} is a draft; expected non-draft PR."
                )
            if existing_remote_pr.title != pr_title or existing_remote_pr.body != pr_body:
                raise ConflictError(
                    f"Existing PR #{existing_remote_pr.number} content does not match expected case fixture."
                )
            remote_pr = existing_remote_pr
        else:
            self._require_active_ownership(lease, heartbeat)
            remote_pr = self._github.create_pull_request(
                repo_rec.full_name,
                title=pr_title,
                body=pr_body,
                head=pr_rec.branch_name,
                base="main",
                draft=False,
            )

        assert_no_secrets(remote_pr.html_url, path="attempt.external_ref")
        validate_pr_transition(pr_rec.pr_state, PRState.PR_OPENED)
        with transaction(self._conn):
            self._require_active_ownership(lease, heartbeat, conn=self._conn)
            now = utc_now_iso()
            cursor = self._conn.execute(
                """
                UPDATE provisioned_prs
                SET pr_number = ?, pr_url = ?, pr_state = ?, updated_at = ?, lease_generation = ?
                WHERE pr_record_id = ? AND lease_generation <= ?
                """,
                (
                    remote_pr.number,
                    remote_pr.html_url,
                    PRState.PR_OPENED.value,
                    now,
                    lease.generation,
                    pr_rec.pr_record_id,
                    lease.generation,
                ),
            )
            if cursor.rowcount != 1:
                raise ConflictError(
                    f"Fenced PR update rejected for attempt {attempt_id!r} "
                    f"at generation {lease.generation}."
                )
            self._conn.execute(
                "UPDATE attempts SET external_ref = ? WHERE attempt_id = ?",
                (remote_pr.html_url, attempt.attempt_id),
            )
        if repo_rec.lifecycle_state != RepoLifecycleState.PR_OPENED:
            repo_rec = self._update_repo_state(
                repo_rec.repo_id,
                RepoLifecycleState.PR_OPENED,
                expected_lease=lease,
                heartbeat=heartbeat,
            )
        updated_pr = self.get_pr_for_attempt(attempt.attempt_id)
        return ProvisioningResult(
            repo=repo_rec,
            pr=updated_pr,
            equivalence=eq_record,
            awaiting_app_access=False,
        )

    def archive_repository(self, attempt_id: str) -> ProviderRepo:
        """Archive the isolated repository for an attempt without assuming billing/webhook stop."""
        repo_rec = self.get_repo_for_attempt(attempt_id)
        if repo_rec is None:
            raise NotFoundError(f"No provisioned repository found for attempt {attempt_id!r}.")
        if repo_rec.lifecycle_state == RepoLifecycleState.ARCHIVED:
            return repo_rec
        if repo_rec.lifecycle_state == RepoLifecycleState.DELETED:
            raise ConflictError(f"Repository {repo_rec.full_name!r} is already deleted.")
        validate_repo_transition(repo_rec.lifecycle_state, RepoLifecycleState.ARCHIVED)
        self._github.archive_repo(repo_rec.owner, repo_rec.repo_name)
        return self._update_repo_state(repo_rec.repo_id, RepoLifecycleState.ARCHIVED)

    def delete_repository(
        self,
        attempt_id: str,
        *,
        expected_full_name: str,
        confirm: bool = False,
    ) -> ProviderRepo:
        """Delete an isolated repository only with confirm=True and exact repository identity match."""
        if confirm is not True:
            raise ValidationError(
                "Repository deletion requires explicit operator confirmation (confirm=True)."
            )
        if not isinstance(expected_full_name, str) or not expected_full_name.strip():
            raise ValidationError("expected_full_name must be a non-empty '<owner>/<repo>' string.")
        repo_rec = self.get_repo_for_attempt(attempt_id)
        if repo_rec is None:
            raise NotFoundError(f"No provisioned repository found for attempt {attempt_id!r}.")
        if repo_rec.full_name != expected_full_name:
            raise ConflictError(
                f"Deletion target mismatch for attempt {attempt_id!r}: "
                f"stored repository is {repo_rec.full_name!r}, expected {expected_full_name!r}."
            )
        if repo_rec.lifecycle_state == RepoLifecycleState.DELETED:
            return repo_rec
        validate_repo_transition(repo_rec.lifecycle_state, RepoLifecycleState.DELETED)
        remote_repo = self._github.get_repo(repo_rec.owner, repo_rec.repo_name)
        if remote_repo.full_name != expected_full_name:
            raise ConflictError(
                f"Remote repository identity mismatch: got {remote_repo.full_name!r}, "
                f"expected {expected_full_name!r}."
            )
        self._github.delete_repo(repo_rec.owner, repo_rec.repo_name)
        return self._update_repo_state(repo_rec.repo_id, RepoLifecycleState.DELETED)
