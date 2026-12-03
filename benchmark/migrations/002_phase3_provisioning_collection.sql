CREATE TABLE provider_repos (
    repo_id TEXT PRIMARY KEY,
    attempt_id TEXT NOT NULL UNIQUE REFERENCES attempts(attempt_id) ON DELETE RESTRICT,
    run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE RESTRICT,
    provider_id TEXT NOT NULL REFERENCES providers(provider_id) ON DELETE RESTRICT,
    case_id TEXT NOT NULL REFERENCES cases(case_id) ON DELETE RESTRICT,
    context_mode TEXT NOT NULL CHECK (
        context_mode IN ('code_only', 'shared_evidence', 'infrastructure_aware')
    ),
    owner TEXT NOT NULL,
    repo_name TEXT NOT NULL,
    full_name TEXT NOT NULL UNIQUE,
    base_branch TEXT NOT NULL DEFAULT 'main',
    base_commit TEXT NOT NULL,
    is_private INTEGER NOT NULL DEFAULT 1 CHECK (is_private = 1),
    lifecycle_state TEXT NOT NULL CHECK (
        lifecycle_state IN (
            'created',
            'seeded',
            'awaiting_app_access',
            'pr_opened',
            'collected',
            'archived',
            'deleted',
            'failed'
        )
    ),
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    lease_generation INTEGER NOT NULL DEFAULT 0 CHECK (lease_generation >= 0)
);

CREATE INDEX idx_provider_repos_lookup
    ON provider_repos (run_id, provider_id, case_id, context_mode);

CREATE TABLE provisioned_prs (
    pr_record_id TEXT PRIMARY KEY,
    attempt_id TEXT NOT NULL UNIQUE REFERENCES attempts(attempt_id) ON DELETE RESTRICT,
    repo_id TEXT NOT NULL REFERENCES provider_repos(repo_id) ON DELETE RESTRICT,
    branch_name TEXT NOT NULL,
    base_commit TEXT NOT NULL,
    head_commit TEXT NOT NULL,
    pr_number INTEGER,
    pr_url TEXT,
    pr_state TEXT NOT NULL CHECK (
        pr_state IN ('pending', 'branch_pushed', 'pr_opened', 'triggered', 'closed', 'failed')
    ),
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    lease_generation INTEGER NOT NULL DEFAULT 0 CHECK (lease_generation >= 0),
    UNIQUE (repo_id, branch_name)
);

CREATE TABLE pr_equivalence_records (
    equivalence_id TEXT PRIMARY KEY,
    attempt_id TEXT NOT NULL UNIQUE REFERENCES attempts(attempt_id) ON DELETE RESTRICT,
    run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE RESTRICT,
    case_id TEXT NOT NULL REFERENCES cases(case_id) ON DELETE RESTRICT,
    context_mode TEXT NOT NULL CHECK (
        context_mode IN ('code_only', 'shared_evidence', 'infrastructure_aware')
    ),
    base_commit_sha TEXT NOT NULL,
    head_commit_sha TEXT NOT NULL,
    base_tree_sha TEXT NOT NULL,
    head_tree_sha TEXT NOT NULL,
    base_tree_manifest_sha256 TEXT NOT NULL,
    head_tree_manifest_sha256 TEXT NOT NULL,
    patch_sha256 TEXT NOT NULL,
    changed_files_json TEXT NOT NULL,
    pr_title_sha256 TEXT NOT NULL,
    pr_body_sha256 TEXT NOT NULL,
    verified_at TEXT NOT NULL,
    lease_generation INTEGER NOT NULL DEFAULT 0 CHECK (lease_generation >= 0)
);

CREATE INDEX idx_equivalence_cohort
    ON pr_equivalence_records (run_id, case_id, context_mode);

CREATE TABLE collection_checkpoints (
    attempt_id TEXT PRIMARY KEY REFERENCES attempts(attempt_id) ON DELETE RESTRICT,
    collection_status TEXT NOT NULL CHECK (
        collection_status IN ('awaiting_signal', 'settling', 'captured', 'timed_out', 'quota_stopped', 'error')
    ),
    check_run_id INTEGER,
    check_conclusion TEXT,
    first_activity_at TEXT,
    provider_completed_at TEXT,
    last_signal_at TEXT,
    collection_cutoff_at TEXT,
    last_polled_at TEXT,
    review_count INTEGER NOT NULL DEFAULT 0,
    inline_comment_count INTEGER NOT NULL DEFAULT 0,
    issue_comment_count INTEGER NOT NULL DEFAULT 0,
    unclassified_count INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT NOT NULL
);

CREATE TABLE observed_events (
    delivery_id TEXT PRIMARY KEY,
    attempt_id TEXT REFERENCES attempts(attempt_id) ON DELETE RESTRICT,
    event_type TEXT NOT NULL,
    received_at TEXT NOT NULL
);

CREATE TABLE provisioning_lease_counters (
    attempt_id TEXT PRIMARY KEY REFERENCES attempts(attempt_id) ON DELETE RESTRICT,
    last_generation INTEGER NOT NULL CHECK (last_generation >= 0)
);

CREATE TABLE provisioning_leases (
    attempt_id TEXT PRIMARY KEY REFERENCES attempts(attempt_id) ON DELETE RESTRICT,
    lease_owner_id TEXT NOT NULL,
    generation INTEGER NOT NULL CHECK (generation >= 1),
    acquired_at TEXT NOT NULL,
    expires_at TEXT NOT NULL,
    acquired_at_epoch REAL NOT NULL,
    expires_at_epoch REAL NOT NULL
);
