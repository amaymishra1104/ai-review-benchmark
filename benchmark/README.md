# Benchmark Core (`benchmark/`)

Core persistence, lifecycle state machine, and deterministic fingerprinting for the Proofline AI Review Benchmarks harness.

## Relationship to the Subject Application & Cases

- The existing root application (`console.py`, `reports.py`, `migrations/001_initial.sql`) and `cases/01`–`08` are the **benchmark fixtures under review** and remain strictly unmodified.
- `benchmark/` manages a **separate** SQLite database (for experiment runs, providers, attempts, and captured review artifacts) and reads `cases/` strictly read-only via `benchmark.cases`.

## Database Initialization

```sh
python -m benchmark.cli --db benchmark.sqlite init --sync-cases
python -m benchmark.cli --db benchmark.sqlite list-runs
python -m benchmark.cli --db benchmark.sqlite inspect-run <run_id>
```

Programmatically, `benchmark.initialize_database(path)` opens a connection with `PRAGMA foreign_keys = ON`, WAL journaling (for file-backed databases), `busy_timeout = 5000`, and applies `benchmark/migrations/*.sql` in strict numeric order inside atomic transactions.

## Core Data Model

- **`runs`**: Experiment runs with UTC timestamp, lifecycle `status`, canonical `config_json`, `config_fingerprint`, and `schema_version`.
- **`providers`**: Independently configured reviewers (`provider_id`, `name`, `config_json`, `enabled`). Secrets and token-like values are rejected by validation.
- **`cases`**: Registered benchmark cases matching `cases/01`–`08` (`case_id`, `title`, non-conflicting `metadata_json`, and `content_fingerprint`).
- **`attempts`**: One `(run_id, provider_id, case_id, input_fingerprint, attempt_number)` observation. Idempotent `create_attempt()` returns existing attempts for identical inputs; explicit `retry_attempt()` creates a new `attempt_number + 1` row without mutating earlier attempts.
- **`review_artifacts`**: Immutable raw reviewer responses (`payload_text`, `payload_sha256`, `content_type`, `captured_at`, `source_ref`) tied to an `attempt_id`.
- **`findings` & `grades`**: Forward-compatible tables for normalized claims and blinded human grading, decoupled from raw artifacts.

## Attempt Lifecycle

Allowed `AttemptStatus` transitions (`benchmark/lifecycle.py`):

- `pending` -> `running`, `skipped`, `failed`, `quota_stopped`
- `running` -> `completed`, `failed`, `timed_out`, `quota_stopped`
- Terminal states (`completed`, `failed`, `timed_out`, `quota_stopped`, `skipped`) reject any further status mutation.

Workers claim pending attempts atomically inside `BEGIN IMMEDIATE` transactions (`claim_attempt`, `claim_next_pending_attempt`), preventing duplicate claims across concurrent workers. `resume_run()` skips completed/skipped pairs, preserves existing pending attempts, surfaces interrupted `running` attempts without silent resets, and optionally creates explicit retries for failed attempts.

## Deterministic Fingerprints

- `compute_run_fingerprint(config)` hashes canonical JSON (`sort_keys=True`, compact separators, UTF-8, `allow_nan=False`) with SHA-256.
- `compute_attempt_fingerprint(...)` hashes `run_fingerprint`, `provider_id`, `provider_config`, `case_id`, `case_fingerprint`, `context_mode`, `base_commit`, `head_commit`, and `extra`.
- Timestamps and random IDs are excluded, and credential-like keys/values are rejected.

## Running Tests

```sh
python -m compileall -q console.py reports.py aws tests benchmark
python -m pytest -v -rx
```

## Current Limitations (Phase 2)

- No GitHub repository/PR provisioning, live provider adapters, webhook collectors, or automated/human grading workflows are implemented yet (reserved for Phases 3–4).
- `findings` and `grades` tables exist in schema form only; repository methods for grading are deferred to Phase 4.
