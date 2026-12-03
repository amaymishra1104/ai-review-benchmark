"""Core benchmark state model, persistence, fingerprinting, and lifecycle management."""

from benchmark.cases import DEFAULT_CASES_DIR, LoadedCaseFixture, discover_case_fixtures, load_case_fixture
from benchmark.db import connect, current_schema_version, initialize_database, migrate, transaction
from benchmark.errors import (
    BenchmarkError,
    ConflictError,
    DatabaseError,
    InvalidStateTransitionError,
    NotFoundError,
    ValidationError,
)
from benchmark.fingerprint import (
    canonical_json,
    compute_attempt_fingerprint,
    compute_run_fingerprint,
    sha256_hex,
)
from benchmark.lifecycle import (
    ALLOWED_ATTEMPT_TRANSITIONS,
    ALLOWED_RUN_TRANSITIONS,
    RETRYABLE_ATTEMPT_STATUSES,
    TERMINAL_ATTEMPT_STATUSES,
    validate_attempt_transition,
    validate_run_transition,
)
from benchmark.models import (
    AttemptStatus,
    BenchmarkCase,
    BenchmarkRun,
    Finding,
    Grade,
    Provider,
    ResumePlan,
    ReviewArtifact,
    ReviewAttempt,
    RunStatus,
)
from benchmark.repository import BenchmarkRepository

__all__ = [
    "ALLOWED_ATTEMPT_TRANSITIONS",
    "ALLOWED_RUN_TRANSITIONS",
    "AttemptStatus",
    "BenchmarkCase",
    "BenchmarkError",
    "BenchmarkRepository",
    "BenchmarkRun",
    "ConflictError",
    "DEFAULT_CASES_DIR",
    "DatabaseError",
    "Finding",
    "Grade",
    "InvalidStateTransitionError",
    "LoadedCaseFixture",
    "NotFoundError",
    "Provider",
    "RETRYABLE_ATTEMPT_STATUSES",
    "ResumePlan",
    "ReviewArtifact",
    "ReviewAttempt",
    "RunStatus",
    "TERMINAL_ATTEMPT_STATUSES",
    "ValidationError",
    "canonical_json",
    "compute_attempt_fingerprint",
    "compute_run_fingerprint",
    "connect",
    "current_schema_version",
    "discover_case_fixtures",
    "initialize_database",
    "load_case_fixture",
    "migrate",
    "sha256_hex",
    "transaction",
    "validate_attempt_transition",
    "validate_run_transition",
]
