ALTER TABLE collection_checkpoints
    RENAME COLUMN provider_completed_at TO provider_reported_completed_at;

ALTER TABLE collection_checkpoints
    ADD COLUMN head_sha TEXT;

ALTER TABLE collection_checkpoints
    ADD COLUMN completion_detected_at TEXT;

ALTER TABLE collection_checkpoints
    ADD COLUMN started_at TEXT;

ALTER TABLE collection_checkpoints
    ADD COLUMN started_at_epoch REAL;

ALTER TABLE collection_checkpoints
    ADD COLUMN settling_deadline_at TEXT;

ALTER TABLE collection_checkpoints
    ADD COLUMN settling_deadline_epoch REAL;

ALTER TABLE collection_checkpoints
    ADD COLUMN first_response_artifact_id TEXT REFERENCES review_artifacts(artifact_id) ON DELETE RESTRICT;

ALTER TABLE collection_checkpoints
    ADD COLUMN last_error_category TEXT;

ALTER TABLE collection_checkpoints
    ADD COLUMN last_error_message TEXT;

CREATE TABLE review_observations (
    observation_id TEXT PRIMARY KEY,
    attempt_id TEXT NOT NULL REFERENCES attempts(attempt_id) ON DELETE RESTRICT,
    surface TEXT NOT NULL CHECK (
        surface IN ('pr_review', 'review_comment', 'issue_comment', 'check_run')
    ),
    external_id TEXT NOT NULL,
    revision INTEGER NOT NULL DEFAULT 1 CHECK (revision >= 1),
    payload_sha256 TEXT NOT NULL,
    is_update INTEGER NOT NULL DEFAULT 0 CHECK (is_update IN (0, 1)),
    previous_observation_id TEXT REFERENCES review_observations(observation_id) ON DELETE RESTRICT,
    is_after_first_response INTEGER NOT NULL DEFAULT 0 CHECK (is_after_first_response IN (0, 1)),
    author_login TEXT,
    author_id INTEGER,
    author_type TEXT,
    app_slug TEXT,
    identity_classification TEXT NOT NULL CHECK (
        identity_classification IN ('provider_bot', 'provider_app', 'human', 'unknown_bot', 'unknown')
    ),
    matched_provider_id TEXT,
    commit_sha_ref TEXT,
    provider_created_at TEXT,
    provider_updated_at TEXT,
    collected_at TEXT NOT NULL,
    raw_payload_json TEXT NOT NULL,
    UNIQUE (attempt_id, surface, external_id, payload_sha256)
);

CREATE INDEX idx_review_observations_attempt_surface
    ON review_observations (attempt_id, surface, external_id, revision);

CREATE INDEX idx_review_observations_attempt_time
    ON review_observations (attempt_id, collected_at);
