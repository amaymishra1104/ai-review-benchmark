"""Data models and status enumerations for benchmark persistence."""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from benchmark.errors import InvalidStateTransitionError


class RunStatus(str, Enum):
    """Lifecycle states for a benchmark experiment run."""

    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    INTERRUPTED = "interrupted"
    CANCELLED = "cancelled"


class ContextMode(str, Enum):
    """Experimental context modes kept strictly separated during comparison."""

    CODE_ONLY = "code_only"
    SHARED_EVIDENCE = "shared_evidence"
    INFRASTRUCTURE_AWARE = "infrastructure_aware"


class RepoLifecycleState(str, Enum):
    """Lifecycle states for an isolated per-attempt GitHub repository."""

    CREATED = "created"
    SEEDED = "seeded"
    AWAITING_APP_ACCESS = "awaiting_app_access"
    PR_OPENED = "pr_opened"
    COLLECTED = "collected"
    ARCHIVED = "archived"
    DELETED = "deleted"
    FAILED = "failed"


class PRState(str, Enum):
    """Lifecycle states for a provisioned pull request."""

    PENDING = "pending"
    BRANCH_PUSHED = "branch_pushed"
    PR_OPENED = "pr_opened"
    TRIGGERED = "triggered"
    CLOSED = "closed"
    FAILED = "failed"


TERMINAL_REPO_LIFECYCLE_STATES: frozenset[RepoLifecycleState] = frozenset(
    {
        RepoLifecycleState.COLLECTED,
        RepoLifecycleState.ARCHIVED,
        RepoLifecycleState.DELETED,
        RepoLifecycleState.FAILED,
    }
)

ALLOWED_REPO_TRANSITIONS: dict[RepoLifecycleState, frozenset[RepoLifecycleState]] = {
    RepoLifecycleState.CREATED: frozenset(
        {
            RepoLifecycleState.SEEDED,
            RepoLifecycleState.FAILED,
            RepoLifecycleState.ARCHIVED,
            RepoLifecycleState.DELETED,
        }
    ),
    RepoLifecycleState.SEEDED: frozenset(
        {
            RepoLifecycleState.AWAITING_APP_ACCESS,
            RepoLifecycleState.PR_OPENED,
            RepoLifecycleState.FAILED,
            RepoLifecycleState.ARCHIVED,
            RepoLifecycleState.DELETED,
        }
    ),
    RepoLifecycleState.AWAITING_APP_ACCESS: frozenset(
        {
            RepoLifecycleState.SEEDED,
            RepoLifecycleState.PR_OPENED,
            RepoLifecycleState.FAILED,
            RepoLifecycleState.ARCHIVED,
            RepoLifecycleState.DELETED,
        }
    ),
    RepoLifecycleState.PR_OPENED: frozenset(
        {
            RepoLifecycleState.COLLECTED,
            RepoLifecycleState.ARCHIVED,
            RepoLifecycleState.DELETED,
            RepoLifecycleState.FAILED,
        }
    ),
    RepoLifecycleState.COLLECTED: frozenset(
        {
            RepoLifecycleState.ARCHIVED,
            RepoLifecycleState.DELETED,
            RepoLifecycleState.FAILED,
        }
    ),
    RepoLifecycleState.ARCHIVED: frozenset({RepoLifecycleState.DELETED}),
    RepoLifecycleState.DELETED: frozenset(),
    RepoLifecycleState.FAILED: frozenset(
        {
            RepoLifecycleState.ARCHIVED,
            RepoLifecycleState.DELETED,
        }
    ),
}

ALLOWED_PR_TRANSITIONS: dict[PRState, frozenset[PRState]] = {
    PRState.PENDING: frozenset({PRState.BRANCH_PUSHED, PRState.FAILED}),
    PRState.BRANCH_PUSHED: frozenset({PRState.PR_OPENED, PRState.CLOSED, PRState.FAILED}),
    PRState.PR_OPENED: frozenset({PRState.TRIGGERED, PRState.CLOSED, PRState.FAILED}),
    PRState.TRIGGERED: frozenset({PRState.CLOSED, PRState.FAILED}),
    PRState.CLOSED: frozenset(),
    PRState.FAILED: frozenset(),
}


def validate_repo_transition(
    current: RepoLifecycleState, target: RepoLifecycleState
) -> None:
    """Verify ``current -> target`` is an allowed repository lifecycle transition."""
    if target not in ALLOWED_REPO_TRANSITIONS[current]:
        raise InvalidStateTransitionError("provider_repo", current.value, target.value)


def validate_pr_transition(current: PRState, target: PRState) -> None:
    """Verify ``current -> target`` is an allowed provisioned-PR lifecycle transition."""
    if target not in ALLOWED_PR_TRANSITIONS[current]:
        raise InvalidStateTransitionError("provisioned_pr", current.value, target.value)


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


@dataclass(frozen=True)
class ProviderRepo:
    """Isolated private GitHub repository bound 1-to-1 to a single attempt."""

    repo_id: str
    attempt_id: str
    run_id: str
    provider_id: str
    case_id: str
    context_mode: ContextMode
    owner: str
    repo_name: str
    full_name: str
    base_branch: str
    base_commit: str
    is_private: bool
    lifecycle_state: RepoLifecycleState
    created_at: str
    updated_at: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ProvisionedPR:
    """Pull request record linked to an isolated attempt repository."""

    pr_record_id: str
    attempt_id: str
    repo_id: str
    branch_name: str
    base_commit: str
    head_commit: str
    pr_number: int | None
    pr_url: str | None
    pr_state: PRState
    created_at: str
    updated_at: str


@dataclass(frozen=True)
class EquivalenceRecord:
    """Cryptographic verification manifest proving exact source & PR equivalence."""

    equivalence_id: str
    attempt_id: str
    run_id: str
    case_id: str
    context_mode: ContextMode
    base_commit_sha: str
    head_commit_sha: str
    base_tree_sha: str
    head_tree_sha: str
    base_tree_manifest_sha256: str
    head_tree_manifest_sha256: str
    patch_sha256: str
    changed_files: tuple[str, ...]
    pr_title_sha256: str
    pr_body_sha256: str
    verified_at: str


@dataclass(frozen=True)
class ProvisioningLease:
    """Exclusive SQLite-backed lease protecting cross-process attempt provisioning."""

    attempt_id: str
    lease_owner_id: str
    generation: int
    acquired_at: str
    expires_at: str
    acquired_at_epoch: float
    expires_at_epoch: float


class ReviewSurface(str, Enum):
    """GitHub pull request surfaces inspected during review collection."""

    PR_REVIEW = "pr_review"
    REVIEW_COMMENT = "review_comment"
    ISSUE_COMMENT = "issue_comment"
    CHECK_RUN = "check_run"


class CollectionStatus(str, Enum):
    """Lifecycle states for review collection on a provisioned attempt PR."""

    AWAITING_SIGNAL = "awaiting_signal"
    SETTLING = "settling"
    CAPTURED = "captured"
    TIMED_OUT = "timed_out"
    QUOTA_STOPPED = "quota_stopped"
    ERROR = "error"


class IdentityClassification(str, Enum):
    """Attribution category assigned to a collected GitHub event or comment."""

    PROVIDER_BOT = "provider_bot"
    PROVIDER_APP = "provider_app"
    HUMAN = "human"
    UNKNOWN_BOT = "unknown_bot"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class CollectionCheckpoint:
    """Resumable per-attempt state persisted across review collection polls."""

    attempt_id: str
    collection_status: CollectionStatus
    head_sha: str | None
    check_run_id: int | None
    check_conclusion: str | None
    first_activity_at: str | None
    provider_reported_completed_at: str | None
    completion_detected_at: str | None
    last_signal_at: str | None
    collection_cutoff_at: str | None
    last_polled_at: str | None
    started_at: str | None
    started_at_epoch: float | None
    settling_deadline_at: str | None
    settling_deadline_epoch: float | None
    first_response_artifact_id: str | None
    review_count: int
    inline_comment_count: int
    issue_comment_count: int
    unclassified_count: int
    last_error_category: str | None
    last_error_message: str | None
    updated_at: str


@dataclass(frozen=True)
class ReviewObservation:
    """Immutable raw GitHub payload revision captured during review collection."""

    observation_id: str
    attempt_id: str
    surface: ReviewSurface
    external_id: str
    revision: int
    payload_sha256: str
    is_update: bool
    previous_observation_id: str | None
    is_after_first_response: bool
    author_login: str | None
    author_id: int | None
    author_type: str | None
    app_slug: str | None
    identity_classification: IdentityClassification
    matched_provider_id: str | None
    commit_sha_ref: str | None
    provider_created_at: str | None
    provider_updated_at: str | None
    collected_at: str
    raw_payload: dict[str, Any]
