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

All Phase 3A tests run offline against temporary SQLite databases and `FakeGitHubClient` or mocked HTTP transports, with zero live network calls or credentials.

## Phase 3A: GitHub Abstraction, Provisioning & Source Equivalence

### GitHub Client Architecture (`benchmark/github_client.py`)

- `GitHubClient` defines a typed protocol for repositories, branches, recursive Git trees, blobs, commit comparisons, PR management, and app installation access checks.
- `RestGitHubClient` implements paginated REST traversal via RFC 8288 `Link` headers, bounded exponential backoff on `403`/`429` rate limits and `5xx`/transport failures, and explicit error mapping for `401`, `403`, `404`, `409`, `422`, and `429`.
- `FakeGitHubClient` mirrors GitHub repository/PR/tree/app-access state in memory for deterministic offline testing.

### Authentication Safety

- Tokens are resolved dynamically via `TokenProvider` (defaulting to `GITHUB_TOKEN` or `GH_TOKEN`) and are never written to SQLite, `runs.config`, `providers.config`, `external_ref`, or log/exception strings.
- Git branch pushes pass ephemeral `AUTHORIZATION: basic ...` headers via `-c http.https://github.com/.extraheader=...` with `GIT_TERMINAL_PROMPT=0` rather than embedding credentials in remote URLs, and all error messages are sanitized.

### Provisioning Lifecycle (`benchmark/provisioner.py`)

- **Per-attempt isolation**: Each `attempt_id` receives a fresh private repository (`provider_repos.attempt_id UNIQUE`). Retries create a new `attempt_id` and therefore a new repository; earlier repositories, PRs, and artifacts are never reused or overwritten.
- **Repository states**: `created` -> `seeded` -> `awaiting_app_access` (if provider app lacks repo access) -> `pr_opened` -> `collected` -> `archived` (default post-collection state) or `deleted` (requires explicit `confirm=True`), plus `failed`.
- **Crash recovery**: Interrupted repo creation adopts an existing remote private repo only after verifying its `main` commit and clean-room tree; interrupted PR creation checks `find_pr_by_head` and adopts an existing matching PR instead of opening a duplicate.
- **Archival vs. deletion**: Archival sets `archived=True` to preserve PR/comment evidence read-only without assuming provider webhooks or billing stop; deletion requires explicit operator confirmation.

### Equivalence Verification (`benchmark/equivalence.py`)

- Verifies recursive Git tree entries (paths, `100644` blob modes, blob SHAs, and raw blob contents) against pinned `upstream/pilot/base` (`README.md`, `console.py`, `migrations/001_initial.sql`, `reports.py`), rejecting extra files, missing files, symlinks, or submodules.
- Verifies pinned `upstream/pilot/<case_id>` head trees, canonical patch SHA-256 against `cases/<id>/change.patch`, PR title/body SHA-256 hashes, `shared_evidence` eligibility (`04`–`06` only), and cross-provider cohort parity before opening any PR.

## Current Limitations (Phase 3A)

- Provider adapters (CodeRabbit, Greptile, Proofline), PR review collection, first-response cutoff capture, and batch orchestration are deferred to Phase 3B.
- `findings` and `grades` repository workflows are deferred to Phase 4.
