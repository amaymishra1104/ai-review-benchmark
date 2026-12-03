"""State-transition policies for benchmark runs and review attempts."""

from benchmark.errors import InvalidStateTransitionError
from benchmark.models import AttemptStatus, RunStatus


TERMINAL_ATTEMPT_STATUSES: frozenset[AttemptStatus] = frozenset(
    {
        AttemptStatus.COMPLETED,
        AttemptStatus.FAILED,
        AttemptStatus.TIMED_OUT,
        AttemptStatus.QUOTA_STOPPED,
        AttemptStatus.SKIPPED,
    }
)

RETRYABLE_ATTEMPT_STATUSES: frozenset[AttemptStatus] = frozenset(
    {
        AttemptStatus.FAILED,
        AttemptStatus.TIMED_OUT,
        AttemptStatus.QUOTA_STOPPED,
    }
)

ALLOWED_ATTEMPT_TRANSITIONS: dict[AttemptStatus, frozenset[AttemptStatus]] = {
    AttemptStatus.PENDING: frozenset(
        {
            AttemptStatus.RUNNING,
            AttemptStatus.SKIPPED,
            AttemptStatus.FAILED,
            AttemptStatus.QUOTA_STOPPED,
        }
    ),
    AttemptStatus.RUNNING: frozenset(
        {
            AttemptStatus.COMPLETED,
            AttemptStatus.FAILED,
            AttemptStatus.TIMED_OUT,
            AttemptStatus.QUOTA_STOPPED,
        }
    ),
    AttemptStatus.COMPLETED: frozenset(),
    AttemptStatus.FAILED: frozenset(),
    AttemptStatus.TIMED_OUT: frozenset(),
    AttemptStatus.QUOTA_STOPPED: frozenset(),
    AttemptStatus.SKIPPED: frozenset(),
}

ALLOWED_RUN_TRANSITIONS: dict[RunStatus, frozenset[RunStatus]] = {
    RunStatus.PENDING: frozenset({RunStatus.RUNNING, RunStatus.CANCELLED}),
    RunStatus.RUNNING: frozenset(
        {RunStatus.COMPLETED, RunStatus.FAILED, RunStatus.INTERRUPTED, RunStatus.CANCELLED}
    ),
    RunStatus.INTERRUPTED: frozenset(
        {RunStatus.RUNNING, RunStatus.FAILED, RunStatus.CANCELLED}
    ),
    RunStatus.COMPLETED: frozenset(),
    RunStatus.FAILED: frozenset(),
    RunStatus.CANCELLED: frozenset(),
}


def validate_attempt_transition(current: AttemptStatus, target: AttemptStatus) -> None:
    """Verify ``current -> target`` is an allowed attempt lifecycle transition."""
    if target not in ALLOWED_ATTEMPT_TRANSITIONS[current]:
        raise InvalidStateTransitionError("attempt", current.value, target.value)


def validate_run_transition(current: RunStatus, target: RunStatus) -> None:
    """Verify ``current -> target`` is an allowed run lifecycle transition."""
    if target not in ALLOWED_RUN_TRANSITIONS[current]:
        raise InvalidStateTransitionError("run", current.value, target.value)
