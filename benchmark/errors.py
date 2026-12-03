"""Domain exception hierarchy for the benchmark harness."""


class BenchmarkError(Exception):
    """Base exception for all benchmark package errors."""


class DatabaseError(BenchmarkError):
    """Raised when an unexpected SQLite persistence error occurs."""


class ValidationError(BenchmarkError):
    """Raised on malformed inputs, invalid identifiers, or disallowed secrets."""


class NotFoundError(BenchmarkError):
    """Raised when a referenced run, provider, case, attempt, or artifact is missing."""


class ConflictError(BenchmarkError):
    """Raised on conflicting state or duplicate active resource operations."""


class InvalidStateTransitionError(BenchmarkError):
    """Raised when an invalid run or attempt status transition is requested."""

    def __init__(self, entity: str, from_status: str, to_status: str, message: str | None = None) -> None:
        self.entity = entity
        self.from_status = from_status
        self.to_status = to_status
        detail = message or f"Invalid {entity} transition: {from_status!r} -> {to_status!r}."
        super().__init__(detail)
