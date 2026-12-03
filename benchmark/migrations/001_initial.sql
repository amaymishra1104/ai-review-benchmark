CREATE TABLE schema_migrations (
    version INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    applied_at TEXT NOT NULL
);

CREATE TABLE runs (
    run_id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    status TEXT NOT NULL CHECK (
        status IN ('pending', 'running', 'completed', 'failed', 'interrupted', 'cancelled')
    ),
    config_json TEXT NOT NULL,
    config_fingerprint TEXT NOT NULL,
    description TEXT,
    schema_version INTEGER NOT NULL
);

CREATE TABLE providers (
    provider_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    config_json TEXT NOT NULL,
    enabled INTEGER NOT NULL DEFAULT 1 CHECK (enabled IN (0, 1)),
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE cases (
    case_id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    metadata_json TEXT NOT NULL,
    content_fingerprint TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE attempts (
    attempt_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE RESTRICT,
    provider_id TEXT NOT NULL REFERENCES providers(provider_id) ON DELETE RESTRICT,
    case_id TEXT NOT NULL REFERENCES cases(case_id) ON DELETE RESTRICT,
    status TEXT NOT NULL CHECK (
        status IN ('pending', 'running', 'completed', 'failed', 'timed_out', 'quota_stopped', 'skipped')
    ),
    attempt_number INTEGER NOT NULL CHECK (attempt_number >= 1),
    input_fingerprint TEXT NOT NULL,
    created_at TEXT NOT NULL,
    started_at TEXT,
    completed_at TEXT,
    error_category TEXT,
    error_message TEXT,
    external_ref TEXT,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    UNIQUE (run_id, provider_id, case_id, input_fingerprint, attempt_number)
);

CREATE INDEX idx_attempts_lookup
    ON attempts (run_id, provider_id, case_id, status);

CREATE INDEX idx_attempts_pending
    ON attempts (run_id, status, created_at, attempt_number, attempt_id);

CREATE TABLE review_artifacts (
    artifact_id TEXT PRIMARY KEY,
    attempt_id TEXT NOT NULL REFERENCES attempts(attempt_id) ON DELETE RESTRICT,
    content_type TEXT NOT NULL,
    payload_text TEXT NOT NULL,
    payload_sha256 TEXT NOT NULL,
    captured_at TEXT NOT NULL,
    source_ref TEXT,
    metadata_json TEXT NOT NULL DEFAULT '{}'
);

CREATE INDEX idx_review_artifacts_attempt
    ON review_artifacts (attempt_id, captured_at);

CREATE TABLE findings (
    finding_id TEXT PRIMARY KEY,
    attempt_id TEXT NOT NULL REFERENCES attempts(attempt_id) ON DELETE RESTRICT,
    artifact_id TEXT REFERENCES review_artifacts(artifact_id) ON DELETE RESTRICT,
    file_path TEXT,
    line_start INTEGER,
    line_end INTEGER,
    severity TEXT,
    summary TEXT NOT NULL,
    details_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);

CREATE INDEX idx_findings_attempt
    ON findings (attempt_id);

CREATE TABLE grades (
    grade_id TEXT PRIMARY KEY,
    attempt_id TEXT NOT NULL REFERENCES attempts(attempt_id) ON DELETE RESTRICT,
    finding_id TEXT REFERENCES findings(finding_id) ON DELETE RESTRICT,
    grader_id TEXT NOT NULL,
    verdict TEXT NOT NULL,
    rationale TEXT NOT NULL,
    blinded INTEGER NOT NULL DEFAULT 1 CHECK (blinded IN (0, 1)),
    metadata_json TEXT NOT NULL DEFAULT '{}',
    graded_at TEXT NOT NULL
);

CREATE INDEX idx_grades_attempt
    ON grades (attempt_id);
