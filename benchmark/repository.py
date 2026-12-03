"""Transactional repository operations for runs, providers, cases, attempts, and artifacts."""

from collections.abc import Mapping, Sequence
import json
import sqlite3
from typing import Any
import uuid

from benchmark.cases import LoadedCaseFixture
from benchmark.db import current_schema_version, transaction, utc_now_iso
from benchmark.errors import (
    ConflictError,
    DatabaseError,
    InvalidStateTransitionError,
    NotFoundError,
    ValidationError,
)
from benchmark.fingerprint import (
    assert_no_secrets,
    canonical_json,
    compute_attempt_fingerprint,
    compute_run_fingerprint,
    normalize_json_value,
    sanitize_error_message,
    sha256_hex,
)
from benchmark.lifecycle import (
    RETRYABLE_ATTEMPT_STATUSES,
    TERMINAL_ATTEMPT_STATUSES,
    validate_attempt_transition,
    validate_run_transition,
)
from benchmark.models import (
    AttemptStatus,
    BenchmarkCase,
    BenchmarkRun,
    Provider,
    ResumePlan,
    ReviewArtifact,
    ReviewAttempt,
    RunStatus,
)


def _require_non_empty(value: str, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValidationError(f"{field_name} must be a non-empty string.")
    return value.strip()


def _normalize_mapping(value: Mapping[str, Any] | None, *, field_name: str) -> dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValidationError(f"{field_name} must be a mapping.")
    normalized = normalize_json_value(value)
    assert_no_secrets(normalized, path=field_name)
    # Validate canonical JSON serializability upfront.
    canonical_json(normalized)
    return normalized


def _validate_optional_ref(value: str | None, field_name: str) -> str | None:
    if value is None:
        return None
    cleaned = _require_non_empty(value, field_name)
    assert_no_secrets(cleaned, path=field_name)
    return cleaned


def _row_to_run(row: sqlite3.Row) -> BenchmarkRun:
    return BenchmarkRun(
        run_id=row["run_id"],
        created_at=row["created_at"],
        status=RunStatus(row["status"]),
        config=json.loads(row["config_json"]),
        config_fingerprint=row["config_fingerprint"],
        description=row["description"],
        schema_version=int(row["schema_version"]),
    )


def _row_to_provider(row: sqlite3.Row) -> Provider:
    return Provider(
        provider_id=row["provider_id"],
        name=row["name"],
        config=json.loads(row["config_json"]),
        enabled=bool(row["enabled"]),
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )


def _row_to_case(row: sqlite3.Row) -> BenchmarkCase:
    return BenchmarkCase(
        case_id=row["case_id"],
        title=row["title"],
        metadata=json.loads(row["metadata_json"]),
        content_fingerprint=row["content_fingerprint"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )


def _row_to_attempt(row: sqlite3.Row) -> ReviewAttempt:
    return ReviewAttempt(
        attempt_id=row["attempt_id"],
        run_id=row["run_id"],
        provider_id=row["provider_id"],
        case_id=row["case_id"],
        status=AttemptStatus(row["status"]),
        attempt_number=int(row["attempt_number"]),
        input_fingerprint=row["input_fingerprint"],
        created_at=row["created_at"],
        started_at=row["started_at"],
        completed_at=row["completed_at"],
        error_category=row["error_category"],
        error_message=row["error_message"],
        external_ref=row["external_ref"],
        metadata=json.loads(row["metadata_json"]),
    )


def _row_to_artifact(row: sqlite3.Row) -> ReviewArtifact:
    return ReviewArtifact(
        artifact_id=row["artifact_id"],
        attempt_id=row["attempt_id"],
        content_type=row["content_type"],
        payload_text=row["payload_text"],
        payload_sha256=row["payload_sha256"],
        captured_at=row["captured_at"],
        source_ref=row["source_ref"],
        metadata=json.loads(row["metadata_json"]),
    )


class BenchmarkRepository:
    """Persistence and lifecycle repository backed by a SQLite connection."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn

    # --- Runs ---

    def create_run(
        self,
        *,
        config: Mapping[str, Any] | None = None,
        description: str | None = None,
        run_id: str | None = None,
    ) -> BenchmarkRun:
        """Create and persist a new benchmark run with a deterministic config fingerprint."""
        normalized_config = _normalize_mapping(config, field_name="run.config")
        resolved_id = _require_non_empty(run_id, "run_id") if run_id is not None else f"run_{uuid.uuid4().hex}"
        if description is not None and not isinstance(description, str):
            raise ValidationError("description must be a string or None.")
        fingerprint = compute_run_fingerprint(normalized_config)
        now = utc_now_iso()
        schema_ver = current_schema_version(self._conn)
        if schema_ver < 1:
            raise DatabaseError("Benchmark database is not migrated; call migrate() first.")

        try:
            with transaction(self._conn):
                existing = self._conn.execute(
                    "SELECT 1 FROM runs WHERE run_id = ?", (resolved_id,)
                ).fetchone()
                if existing is not None:
                    raise ConflictError(f"Run {resolved_id!r} already exists.")
                self._conn.execute(
                    """
                    INSERT INTO runs (
                        run_id, created_at, status, config_json, config_fingerprint, description, schema_version
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        resolved_id,
                        now,
                        RunStatus.PENDING.value,
                        canonical_json(normalized_config),
                        fingerprint,
                        description,
                        schema_ver,
                    ),
                )
        except sqlite3.Error as error:
            raise DatabaseError(f"Failed to create run {resolved_id!r}: {error}") from error
        return self.get_run(resolved_id)

    def get_run(self, run_id: str) -> BenchmarkRun:
        """Fetch one benchmark run by ID or raise NotFoundError."""
        rid = _require_non_empty(run_id, "run_id")
        try:
            row = self._conn.execute("SELECT * FROM runs WHERE run_id = ?", (rid,)).fetchone()
        except sqlite3.Error as error:
            raise DatabaseError(f"Failed to read run {rid!r}: {error}") from error
        if row is None:
            raise NotFoundError(f"Run not found: {rid!r}.")
        return _row_to_run(row)

    def list_runs(self, *, status: RunStatus | None = None) -> list[BenchmarkRun]:
        """List runs ordered by creation timestamp descending, with deterministic rowid tiebreaker."""
        query = "SELECT * FROM runs"
        params: list[Any] = []
        if status is not None:
            query += " WHERE status = ?"
            params.append(status.value)
        query += " ORDER BY created_at DESC, rowid DESC"
        try:
            rows = self._conn.execute(query, params).fetchall()
        except sqlite3.Error as error:
            raise DatabaseError(f"Failed to list runs: {error}") from error
        return [_row_to_run(row) for row in rows]

    def transition_run_status(self, run_id: str, target_status: RunStatus) -> BenchmarkRun:
        """Transition a run to a valid target status."""
        with transaction(self._conn):
            run = self.get_run(run_id)
            validate_run_transition(run.status, target_status)
            self._conn.execute(
                "UPDATE runs SET status = ? WHERE run_id = ?",
                (target_status.value, run_id),
            )
        return self.get_run(run_id)

    # --- Providers ---

    def register_provider(
        self,
        *,
        provider_id: str,
        name: str,
        config: Mapping[str, Any] | None = None,
        enabled: bool = True,
    ) -> Provider:
        """Register or update a reviewer provider (rejecting any credential-like fields)."""
        pid = _require_non_empty(provider_id, "provider_id")
        pname = _require_non_empty(name, "name")
        if not isinstance(enabled, bool):
            raise ValidationError("enabled must be a boolean.")
        normalized_config = _normalize_mapping(config, field_name="provider.config")
        now = utc_now_iso()

        with transaction(self._conn):
            existing = self._conn.execute(
                "SELECT * FROM providers WHERE provider_id = ?", (pid,)
            ).fetchone()
            if existing is None:
                self._conn.execute(
                    """
                    INSERT INTO providers (provider_id, name, config_json, enabled, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (pid, pname, canonical_json(normalized_config), int(enabled), now, now),
                )
            else:
                self._conn.execute(
                    """
                    UPDATE providers
                    SET name = ?, config_json = ?, enabled = ?, updated_at = ?
                    WHERE provider_id = ?
                    """,
                    (pname, canonical_json(normalized_config), int(enabled), now, pid),
                )
        return self.get_provider(pid)

    def get_provider(self, provider_id: str) -> Provider:
        """Fetch a registered provider by ID or raise NotFoundError."""
        _require_non_empty(provider_id, "provider_id")
        try:
            row = self._conn.execute(
                "SELECT * FROM providers WHERE provider_id = ?", (provider_id,)
            ).fetchone()
        except sqlite3.Error as error:
            raise DatabaseError(f"Failed to read provider {provider_id!r}: {error}") from error
        if row is None:
            raise NotFoundError(f"Provider not found: {provider_id!r}.")
        return _row_to_provider(row)

    def list_providers(self, *, enabled_only: bool = False) -> list[Provider]:
        """List registered providers ordered by provider_id."""
        query = "SELECT * FROM providers"
        if enabled_only:
            query += " WHERE enabled = 1"
        query += " ORDER BY provider_id ASC"
        try:
            rows = self._conn.execute(query).fetchall()
        except sqlite3.Error as error:
            raise DatabaseError(f"Failed to list providers: {error}") from error
        return [_row_to_provider(row) for row in rows]

    # --- Cases ---

    def register_case(
        self,
        *,
        case_id: str,
        title: str,
        metadata: Mapping[str, Any] | None = None,
        content_fingerprint: str | None = None,
    ) -> BenchmarkCase:
        """Register or update a benchmark case definition."""
        cid = _require_non_empty(case_id, "case_id")
        ctitle = _require_non_empty(title, "title")
        normalized_meta = _normalize_mapping(metadata, field_name="case.metadata")
        if content_fingerprint is not None:
            _require_non_empty(content_fingerprint, "content_fingerprint")
        now = utc_now_iso()

        with transaction(self._conn):
            existing = self._conn.execute(
                "SELECT * FROM cases WHERE case_id = ?", (cid,)
            ).fetchone()
            if existing is None:
                self._conn.execute(
                    """
                    INSERT INTO cases (case_id, title, metadata_json, content_fingerprint, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (cid, ctitle, canonical_json(normalized_meta), content_fingerprint, now, now),
                )
            else:
                self._conn.execute(
                    """
                    UPDATE cases
                    SET title = ?, metadata_json = ?, content_fingerprint = ?, updated_at = ?
                    WHERE case_id = ?
                    """,
                    (ctitle, canonical_json(normalized_meta), content_fingerprint, now, cid),
                )
        return self.get_case(cid)

    def register_case_fixture(self, fixture: LoadedCaseFixture) -> BenchmarkCase:
        """Register a benchmark case directly from a read-only ``LoadedCaseFixture``."""
        return self.register_case(
            case_id=fixture.case_id,
            title=fixture.title,
            metadata=fixture.to_metadata(),
            content_fingerprint=fixture.content_fingerprint,
        )

    def get_case(self, case_id: str) -> BenchmarkCase:
        """Fetch a registered benchmark case by ID or raise NotFoundError."""
        _require_non_empty(case_id, "case_id")
        try:
            row = self._conn.execute(
                "SELECT * FROM cases WHERE case_id = ?", (case_id,)
            ).fetchone()
        except sqlite3.Error as error:
            raise DatabaseError(f"Failed to read case {case_id!r}: {error}") from error
        if row is None:
            raise NotFoundError(f"Case not found: {case_id!r}.")
        return _row_to_case(row)

    def list_cases(self) -> list[BenchmarkCase]:
        """List registered cases ordered by case_id."""
        try:
            rows = self._conn.execute("SELECT * FROM cases ORDER BY case_id ASC").fetchall()
        except sqlite3.Error as error:
            raise DatabaseError(f"Failed to list cases: {error}") from error
        return [_row_to_case(row) for row in rows]

    # --- Attempts ---

    def _compute_attempt_fingerprint(
        self,
        run: BenchmarkRun,
        provider: Provider,
        case: BenchmarkCase,
        *,
        context_mode: str,
        base_commit: str | None,
        head_commit: str | None,
        extra: Mapping[str, Any] | None,
    ) -> str:
        return compute_attempt_fingerprint(
            run_fingerprint=run.config_fingerprint,
            provider_id=provider.provider_id,
            provider_config=provider.config,
            case_id=case.case_id,
            case_fingerprint=case.content_fingerprint,
            context_mode=context_mode,
            base_commit=base_commit,
            head_commit=head_commit,
            extra=extra,
        )

    def create_attempt(
        self,
        *,
        run_id: str,
        provider_id: str,
        case_id: str,
        context_mode: str = "code_only",
        base_commit: str | None = None,
        head_commit: str | None = None,
        extra_inputs: Mapping[str, Any] | None = None,
        metadata: Mapping[str, Any] | None = None,
        external_ref: str | None = None,
        allow_disabled_provider: bool = False,
    ) -> ReviewAttempt:
        """Create a pending attempt idempotently for (run, provider, case, input_fingerprint).

        If an attempt already exists for the same run, provider, case, and
        configuration/input fingerprint, returns the latest existing record
        without creating a duplicate or modifying its state.
        """
        _require_non_empty(context_mode, "context_mode")
        normalized_extra = _normalize_mapping(extra_inputs, field_name="attempt.extra_inputs")
        normalized_meta = _normalize_mapping(metadata, field_name="attempt.metadata")
        clean_ref = _validate_optional_ref(external_ref, "attempt.external_ref")

        with transaction(self._conn):
            run = self.get_run(run_id)
            if run.status in {RunStatus.COMPLETED, RunStatus.FAILED, RunStatus.CANCELLED}:
                raise InvalidStateTransitionError(
                    "run",
                    run.status.value,
                    AttemptStatus.PENDING.value,
                    f"Cannot create attempt for terminal run {run.run_id!r} in status {run.status.value!r}.",
                )
            provider = self.get_provider(provider_id)
            case = self.get_case(case_id)
            if not provider.enabled and not allow_disabled_provider:
                raise ValidationError(f"Provider {provider_id!r} is disabled.")

            fingerprint = self._compute_attempt_fingerprint(
                run,
                provider,
                case,
                context_mode=context_mode,
                base_commit=base_commit,
                head_commit=head_commit,
                extra=normalized_extra,
            )

            existing = self._conn.execute(
                """
                SELECT * FROM attempts
                WHERE run_id = ? AND provider_id = ? AND case_id = ? AND input_fingerprint = ?
                ORDER BY attempt_number DESC
                LIMIT 1
                """,
                (run.run_id, provider.provider_id, case.case_id, fingerprint),
            ).fetchone()
            if existing is not None:
                return _row_to_attempt(existing)

            attempt_id = f"att_{uuid.uuid4().hex}"
            now = utc_now_iso()
            self._conn.execute(
                """
                INSERT INTO attempts (
                    attempt_id, run_id, provider_id, case_id, status, attempt_number,
                    input_fingerprint, created_at, external_ref, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    attempt_id,
                    run.run_id,
                    provider.provider_id,
                    case.case_id,
                    AttemptStatus.PENDING.value,
                    1,
                    fingerprint,
                    now,
                    clean_ref,
                    canonical_json(normalized_meta),
                ),
            )
        return self.get_attempt(attempt_id)

    def retry_attempt(
        self,
        attempt_id: str,
        *,
        metadata: Mapping[str, Any] | None = None,
        external_ref: str | None = None,
    ) -> ReviewAttempt:
        """Explicitly create a new pending retry attempt for a failed/timed_out/quota_stopped attempt.

        Preserves the prior attempt and all of its artifacts untouched.
        """
        normalized_meta = _normalize_mapping(metadata, field_name="attempt.metadata")
        clean_ref = _validate_optional_ref(external_ref, "attempt.external_ref")
        with transaction(self._conn):
            prior = self.get_attempt(attempt_id)
            if prior.status not in RETRYABLE_ATTEMPT_STATUSES:
                raise InvalidStateTransitionError(
                    "attempt",
                    prior.status.value,
                    AttemptStatus.PENDING.value,
                    f"Only failed, timed_out, or quota_stopped attempts can be retried; "
                    f"attempt {attempt_id!r} is {prior.status.value!r}.",
                )
            active = self._conn.execute(
                """
                SELECT attempt_id FROM attempts
                WHERE run_id = ? AND provider_id = ? AND case_id = ? AND input_fingerprint = ?
                  AND status IN ('pending', 'running')
                LIMIT 1
                """,
                (prior.run_id, prior.provider_id, prior.case_id, prior.input_fingerprint),
            ).fetchone()
            if active is not None:
                raise ConflictError(
                    f"An active attempt ({active['attempt_id']}) already exists for this configuration."
                )

            max_row = self._conn.execute(
                """
                SELECT COALESCE(MAX(attempt_number), 0) FROM attempts
                WHERE run_id = ? AND provider_id = ? AND case_id = ? AND input_fingerprint = ?
                """,
                (prior.run_id, prior.provider_id, prior.case_id, prior.input_fingerprint),
            ).fetchone()
            next_number = int(max_row[0]) + 1
            new_attempt_id = f"att_{uuid.uuid4().hex}"
            merged_meta = {**normalized_meta, "retried_from_attempt_id": prior.attempt_id}
            self._conn.execute(
                """
                INSERT INTO attempts (
                    attempt_id, run_id, provider_id, case_id, status, attempt_number,
                    input_fingerprint, created_at, external_ref, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    new_attempt_id,
                    prior.run_id,
                    prior.provider_id,
                    prior.case_id,
                    AttemptStatus.PENDING.value,
                    next_number,
                    prior.input_fingerprint,
                    utc_now_iso(),
                    clean_ref,
                    canonical_json(merged_meta),
                ),
            )
        return self.get_attempt(new_attempt_id)

    def get_attempt(self, attempt_id: str) -> ReviewAttempt:
        """Fetch an attempt by ID or raise NotFoundError."""
        _require_non_empty(attempt_id, "attempt_id")
        try:
            row = self._conn.execute(
                "SELECT * FROM attempts WHERE attempt_id = ?", (attempt_id,)
            ).fetchone()
        except sqlite3.Error as error:
            raise DatabaseError(f"Failed to read attempt {attempt_id!r}: {error}") from error
        if row is None:
            raise NotFoundError(f"Attempt not found: {attempt_id!r}.")
        return _row_to_attempt(row)

    def list_attempts(
        self,
        *,
        run_id: str | None = None,
        provider_id: str | None = None,
        case_id: str | None = None,
        status: AttemptStatus | None = None,
    ) -> list[ReviewAttempt]:
        """List attempts filtered by any combination of run, provider, case, and status."""
        clauses: list[str] = []
        params: list[Any] = []
        if run_id is not None:
            clauses.append("run_id = ?")
            params.append(run_id)
        if provider_id is not None:
            clauses.append("provider_id = ?")
            params.append(provider_id)
        if case_id is not None:
            clauses.append("case_id = ?")
            params.append(case_id)
        if status is not None:
            clauses.append("status = ?")
            params.append(status.value)

        query = "SELECT * FROM attempts"
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        query += " ORDER BY created_at ASC, attempt_number ASC, rowid ASC"
        try:
            rows = self._conn.execute(query, params).fetchall()
        except sqlite3.Error as error:
            raise DatabaseError(f"Failed to list attempts: {error}") from error
        return [_row_to_attempt(row) for row in rows]

    def claim_attempt(
        self,
        attempt_id: str,
        *,
        worker_id: str | None = None,
    ) -> ReviewAttempt:
        """Atomically claim a specific pending attempt for execution.

        Uses BEGIN IMMEDIATE so two concurrent workers cannot claim the same attempt.
        """
        with transaction(self._conn):
            attempt = self.get_attempt(attempt_id)
            validate_attempt_transition(attempt.status, AttemptStatus.RUNNING)
            meta = dict(attempt.metadata)
            if worker_id is not None:
                meta["worker_id"] = _require_non_empty(worker_id, "worker_id")
            now = utc_now_iso()
            cursor = self._conn.execute(
                """
                UPDATE attempts
                SET status = ?, started_at = ?, metadata_json = ?
                WHERE attempt_id = ? AND status = ?
                """,
                (
                    AttemptStatus.RUNNING.value,
                    now,
                    canonical_json(meta),
                    attempt_id,
                    AttemptStatus.PENDING.value,
                ),
            )
            if cursor.rowcount != 1:
                raise ConflictError(f"Attempt {attempt_id!r} was concurrently claimed.")
        return self.get_attempt(attempt_id)

    def claim_next_pending_attempt(
        self,
        run_id: str,
        *,
        provider_id: str | None = None,
        worker_id: str | None = None,
    ) -> ReviewAttempt | None:
        """Atomically claim the next oldest pending attempt in a run, or return None."""
        _require_non_empty(run_id, "run_id")
        with transaction(self._conn):
            self.get_run(run_id)
            query = "SELECT attempt_id FROM attempts WHERE run_id = ? AND status = ?"
            params: list[Any] = [run_id, AttemptStatus.PENDING.value]
            if provider_id is not None:
                query += " AND provider_id = ?"
                params.append(provider_id)
            query += " ORDER BY created_at ASC, attempt_number ASC, rowid ASC LIMIT 1"
            row = self._conn.execute(query, params).fetchone()
            if row is None:
                return None
            return self.claim_attempt(row["attempt_id"], worker_id=worker_id)

    def _finish_attempt(
        self,
        attempt_id: str,
        *,
        target_status: AttemptStatus,
        error_category: str | None = None,
        error_message: str | None = None,
        external_ref: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> ReviewAttempt:
        extra_meta = _normalize_mapping(metadata, field_name="attempt.metadata")
        clean_ref = _validate_optional_ref(external_ref, "attempt.external_ref")
        safe_message = (
            sanitize_error_message(error_message) if error_message is not None else None
        )
        if error_category is not None:
            _require_non_empty(error_category, "error_category")

        with transaction(self._conn):
            attempt = self.get_attempt(attempt_id)
            validate_attempt_transition(attempt.status, target_status)
            merged_meta = {**attempt.metadata, **extra_meta}
            resolved_ref = clean_ref if clean_ref is not None else attempt.external_ref
            self._conn.execute(
                """
                UPDATE attempts
                SET status = ?, completed_at = ?, error_category = ?, error_message = ?,
                    external_ref = ?, metadata_json = ?
                WHERE attempt_id = ?
                """,
                (
                    target_status.value,
                    utc_now_iso(),
                    error_category,
                    safe_message,
                    resolved_ref,
                    canonical_json(merged_meta),
                    attempt_id,
                ),
            )
        return self.get_attempt(attempt_id)

    def complete_attempt(
        self,
        attempt_id: str,
        *,
        external_ref: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> ReviewAttempt:
        """Mark a running attempt as completed."""
        return self._finish_attempt(
            attempt_id,
            target_status=AttemptStatus.COMPLETED,
            external_ref=external_ref,
            metadata=metadata,
        )

    def fail_attempt(
        self,
        attempt_id: str,
        *,
        error_category: str,
        error_message: str,
        external_ref: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> ReviewAttempt:
        """Mark a pending or running attempt as failed with sanitized error metadata."""
        return self._finish_attempt(
            attempt_id,
            target_status=AttemptStatus.FAILED,
            error_category=error_category,
            error_message=_require_non_empty(error_message, "error_message"),
            external_ref=external_ref,
            metadata=metadata,
        )

    def timeout_attempt(
        self,
        attempt_id: str,
        *,
        error_message: str = "Attempt timed out",
        external_ref: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> ReviewAttempt:
        """Mark a running attempt as timed_out."""
        return self._finish_attempt(
            attempt_id,
            target_status=AttemptStatus.TIMED_OUT,
            error_category="timeout",
            error_message=_require_non_empty(error_message, "error_message"),
            external_ref=external_ref,
            metadata=metadata,
        )

    def quota_stop_attempt(
        self,
        attempt_id: str,
        *,
        error_message: str = "Provider quota limit reached",
        external_ref: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> ReviewAttempt:
        """Mark a pending or running attempt as quota_stopped."""
        return self._finish_attempt(
            attempt_id,
            target_status=AttemptStatus.QUOTA_STOPPED,
            error_category="quota_exceeded",
            error_message=_require_non_empty(error_message, "error_message"),
            external_ref=external_ref,
            metadata=metadata,
        )

    def skip_attempt(
        self,
        attempt_id: str,
        *,
        reason: str = "Skipped",
        metadata: Mapping[str, Any] | None = None,
    ) -> ReviewAttempt:
        """Mark a pending attempt as skipped."""
        return self._finish_attempt(
            attempt_id,
            target_status=AttemptStatus.SKIPPED,
            error_category="skipped",
            error_message=_require_non_empty(reason, "reason"),
            metadata=metadata,
        )

    # --- Immutable Review Artifacts ---

    def save_artifact(
        self,
        *,
        attempt_id: str,
        content_type: str,
        payload_text: str | None = None,
        payload_json: Any = None,
        source_ref: str | None = None,
        metadata: Mapping[str, Any] | None = None,
        artifact_id: str | None = None,
    ) -> ReviewArtifact:
        """Persist an immutable raw review artifact for an attempt.

        Exactly one of ``payload_text`` or ``payload_json`` must be provided.
        """
        if (payload_text is None) == (payload_json is None):
            raise ValidationError("Provide exactly one of payload_text or payload_json.")
        ctype = _require_non_empty(content_type, "content_type")
        normalized_meta = _normalize_mapping(metadata, field_name="artifact.metadata")
        clean_source_ref = _validate_optional_ref(source_ref, "artifact.source_ref")
        if payload_json is not None:
            serialized_payload = canonical_json(payload_json)
        else:
            if not isinstance(payload_text, str):
                raise ValidationError("payload_text must be a string.")
            serialized_payload = payload_text
        payload_hash = sha256_hex(serialized_payload)
        resolved_id = (
            _require_non_empty(artifact_id, "artifact_id")
            if artifact_id is not None
            else f"art_{uuid.uuid4().hex}"
        )

        with transaction(self._conn):
            self.get_attempt(attempt_id)
            existing = self._conn.execute(
                "SELECT 1 FROM review_artifacts WHERE artifact_id = ?", (resolved_id,)
            ).fetchone()
            if existing is not None:
                raise ConflictError(f"Artifact {resolved_id!r} already exists and is immutable.")
            self._conn.execute(
                """
                INSERT INTO review_artifacts (
                    artifact_id, attempt_id, content_type, payload_text, payload_sha256,
                    captured_at, source_ref, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    resolved_id,
                    attempt_id,
                    ctype,
                    serialized_payload,
                    payload_hash,
                    utc_now_iso(),
                    clean_source_ref,
                    canonical_json(normalized_meta),
                ),
            )
        return self.get_artifact(resolved_id)

    def get_artifact(self, artifact_id: str) -> ReviewArtifact:
        """Fetch an artifact by ID or raise NotFoundError."""
        _require_non_empty(artifact_id, "artifact_id")
        try:
            row = self._conn.execute(
                "SELECT * FROM review_artifacts WHERE artifact_id = ?", (artifact_id,)
            ).fetchone()
        except sqlite3.Error as error:
            raise DatabaseError(f"Failed to read artifact {artifact_id!r}: {error}") from error
        if row is None:
            raise NotFoundError(f"Artifact not found: {artifact_id!r}.")
        return _row_to_artifact(row)

    def list_artifacts(self, attempt_id: str) -> list[ReviewArtifact]:
        """List all immutable artifacts captured for an attempt in capture order."""
        _require_non_empty(attempt_id, "attempt_id")
        self.get_attempt(attempt_id)
        try:
            rows = self._conn.execute(
                """
                SELECT * FROM review_artifacts
                WHERE attempt_id = ?
                ORDER BY captured_at ASC, rowid ASC
                """,
                (attempt_id,),
            ).fetchall()
        except sqlite3.Error as error:
            raise DatabaseError(f"Failed to list artifacts for {attempt_id!r}: {error}") from error
        return [_row_to_artifact(row) for row in rows]

    # --- Resume ---

    def resume_run(
        self,
        run_id: str,
        *,
        provider_ids: Sequence[str],
        case_ids: Sequence[str],
        context_mode: str = "code_only",
        base_commit: str | None = None,
        head_commit: str | None = None,
        extra_inputs: Mapping[str, Any] | None = None,
        retry_failed: bool = False,
    ) -> ResumePlan:
        """Prepare or resume an incomplete run without duplicating completed or pending attempts.

        - Completed and skipped pairs are left untouched and never re-queued.
        - Existing pending attempts are returned without creating duplicates.
        - Interrupted ``running`` attempts are surfaced without silently resetting state.
        - Missing pairs are created idempotently as ``attempt_number=1``.
        - If ``retry_failed=True``, terminal retryable attempts explicitly create a new
          ``attempt_number + 1`` record while preserving full attempt history.
        """
        _require_non_empty(context_mode, "context_mode")
        normalized_extra = _normalize_mapping(extra_inputs, field_name="attempt.extra_inputs")
        if isinstance(provider_ids, (str, bytes)) or isinstance(case_ids, (str, bytes)):
            raise ValidationError("provider_ids and case_ids must be sequences of ID strings.")
        unique_provider_ids = list(
            dict.fromkeys(_require_non_empty(pid, "provider_id") for pid in provider_ids)
        )
        unique_case_ids = list(
            dict.fromkeys(_require_non_empty(cid, "case_id") for cid in case_ids)
        )

        with transaction(self._conn):
            run = self.get_run(run_id)
            if run.status in {RunStatus.PENDING, RunStatus.INTERRUPTED}:
                self.transition_run_status(run_id, RunStatus.RUNNING)
            elif run.status != RunStatus.RUNNING:
                raise InvalidStateTransitionError(
                    "run",
                    run.status.value,
                    RunStatus.RUNNING.value,
                    f"Run {run_id!r} in status {run.status.value!r} cannot be resumed.",
                )

            pending: list[ReviewAttempt] = []
            completed: list[ReviewAttempt] = []
            interrupted_running: list[ReviewAttempt] = []
            terminal_incomplete: list[ReviewAttempt] = []
            newly_created = 0

            for pid in unique_provider_ids:
                provider = self.get_provider(pid)
                for cid in unique_case_ids:
                    case = self.get_case(cid)
                    fingerprint = self._compute_attempt_fingerprint(
                        run,
                        provider,
                        case,
                        context_mode=context_mode,
                        base_commit=base_commit,
                        head_commit=head_commit,
                        extra=normalized_extra,
                    )
                    existing_rows = self._conn.execute(
                        """
                        SELECT * FROM attempts
                        WHERE run_id = ? AND provider_id = ? AND case_id = ? AND input_fingerprint = ?
                        ORDER BY attempt_number DESC
                        """,
                        (run.run_id, provider.provider_id, case.case_id, fingerprint),
                    ).fetchall()
                    if not existing_rows:
                        created = self.create_attempt(
                            run_id=run.run_id,
                            provider_id=provider.provider_id,
                            case_id=case.case_id,
                            context_mode=context_mode,
                            base_commit=base_commit,
                            head_commit=head_commit,
                            extra_inputs=normalized_extra,
                        )
                        pending.append(created)
                        newly_created += 1
                        continue

                    latest = _row_to_attempt(existing_rows[0])
                    if latest.status in {AttemptStatus.COMPLETED, AttemptStatus.SKIPPED}:
                        completed.append(latest)
                    elif latest.status == AttemptStatus.PENDING:
                        pending.append(latest)
                    elif latest.status == AttemptStatus.RUNNING:
                        interrupted_running.append(latest)
                    elif latest.status in RETRYABLE_ATTEMPT_STATUSES:
                        if retry_failed:
                            retried = self.retry_attempt(latest.attempt_id)
                            pending.append(retried)
                            newly_created += 1
                        else:
                            terminal_incomplete.append(latest)
                    else:
                        assert latest.status in TERMINAL_ATTEMPT_STATUSES
                        terminal_incomplete.append(latest)

            return ResumePlan(
                run_id=run_id,
                pending_attempts=tuple(pending),
                completed_attempts=tuple(completed),
                interrupted_running_attempts=tuple(interrupted_running),
                terminal_incomplete_attempts=tuple(terminal_incomplete),
                newly_created_count=newly_created,
            )
