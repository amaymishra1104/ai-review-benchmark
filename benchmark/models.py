"""Data models and status enumerations for benchmark persistence."""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class RunStatus(str, Enum):
    """Lifecycle states for a benchmark experiment run."""

    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    INTERRUPTED = "interrupted"
    CANCELLED = "cancelled"


class AttemptStatus(str, Enum):
    """Lifecycle states for a single provider-by-case review attempt."""

    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    TIMED_OUT = "timed_out"
    QUOTA_STOPPED = "quota_stopped"
    SKIPPED = "skipped"


@dataclass(frozen=True)
class BenchmarkRun:
    """One benchmark experiment configured with fixed settings."""

    run_id: str
    created_at: str
    status: RunStatus
    config: dict[str, Any]
    config_fingerprint: str
    description: str | None
    schema_version: int


@dataclass(frozen=True)
class Provider:
    """An independently configured AI code-review provider (without secrets)."""

    provider_id: str
    name: str
    config: dict[str, Any]
    enabled: bool
    created_at: str
    updated_at: str


@dataclass(frozen=True)
class BenchmarkCase:
    """A benchmark review case corresponding to a repository case fixture."""

    case_id: str
    title: str
    metadata: dict[str, Any]
    content_fingerprint: str | None
    created_at: str
    updated_at: str


@dataclass(frozen=True)
class ReviewAttempt:
    """One attempt of one provider reviewing one case within a benchmark run."""

    attempt_id: str
    run_id: str
    provider_id: str
    case_id: str
    status: AttemptStatus
    attempt_number: int
    input_fingerprint: str
    created_at: str
    started_at: str | None
    completed_at: str | None
    error_category: str | None
    error_message: str | None
    external_ref: str | None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ReviewArtifact:
    """Immutable raw output payload captured from a review attempt."""

    artifact_id: str
    attempt_id: str
    content_type: str
    payload_text: str
    payload_sha256: str
    captured_at: str
    source_ref: str | None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Finding:
    """Normalized finding placeholder linked to an attempt and optional artifact."""

    finding_id: str
    attempt_id: str
    artifact_id: str | None
    file_path: str | None
    line_start: int | None
    line_end: int | None
    severity: str | None
    summary: str
    details: dict[str, Any]
    created_at: str


@dataclass(frozen=True)
class Grade:
    """Human evaluation record decoupled from raw reviewer artifacts."""

    grade_id: str
    attempt_id: str
    finding_id: str | None
    grader_id: str
    verdict: str
    rationale: str
    blinded: bool
    metadata: dict[str, Any]
    graded_at: str


@dataclass(frozen=True)
class ResumePlan:
    """Summary produced when preparing or resuming an incomplete benchmark run."""

    run_id: str
    pending_attempts: tuple[ReviewAttempt, ...]
    completed_attempts: tuple[ReviewAttempt, ...]
    interrupted_running_attempts: tuple[ReviewAttempt, ...]
    terminal_incomplete_attempts: tuple[ReviewAttempt, ...]
    newly_created_count: int
