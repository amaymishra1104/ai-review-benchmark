"""Tests for BenchmarkRepository lifecycle, concurrency, artifacts, resume, and CLI."""

from contextlib import closing
import json
from pathlib import Path
import threading

import pytest

from benchmark.cases import discover_case_fixtures, load_case_fixture
from benchmark.cli import main as cli_main
from benchmark.db import connect, initialize_database
from benchmark.errors import (
    ConflictError,
    InvalidStateTransitionError,
    NotFoundError,
    ValidationError,
)
from benchmark.models import AttemptStatus, RunStatus
from benchmark.repository import BenchmarkRepository


def _setup_repo(db_path: Path) -> tuple[BenchmarkRepository, object]:
    conn = initialize_database(db_path)
    repo = BenchmarkRepository(conn)
    return repo, conn


def test_case_fixture_discovery_reads_all_eight_cases_without_mutation() -> None:
    fixtures = discover_case_fixtures()
    assert [f.case_id for f in fixtures] == ["01", "02", "03", "04", "05", "06", "07", "08"]
    assert [f.case_id for f in fixtures if f.has_evidence] == ["04", "05", "06"]
    case_04 = load_case_fixture("04")
    assert case_04.title == "Retire the legacy delivery column"
    assert len(case_04.content_fingerprint) == 64


def test_run_provider_and_case_registration_and_retrieval(tmp_path: Path) -> None:
    repo, conn = _setup_repo(tmp_path / "bench.sqlite")
    with closing(conn):
        run = repo.create_run(
            config={"batch": "pilot", "context_mode": "code_only"},
            description="Initial pilot run",
        )
        fetched_run = repo.get_run(run.run_id)
        assert fetched_run == run
        assert fetched_run.status == RunStatus.PENDING
        assert fetched_run.schema_version == 1

        prov = repo.register_provider(
            provider_id="proofline",
            name="Proofline Reviewer",
            config={"plan": "hosted", "auto_review": True},
        )
        assert prov.enabled is True
        assert repo.get_provider("proofline") == prov

        fixture = load_case_fixture("01")
        case = repo.register_case_fixture(fixture)
        assert case.case_id == "01"
        assert case.title == fixture.title
        assert repo.get_case("01") == case
        assert len(repo.list_runs()) == 1
        assert len(repo.list_providers()) == 1
        assert len(repo.list_cases()) == 1


def test_attempt_creation_is_idempotent_for_matching_inputs(tmp_path: Path) -> None:
    repo, conn = _setup_repo(tmp_path / "idempotent.sqlite")
    with closing(conn):
        run = repo.create_run(config={"batch": "pilot"})
        repo.register_provider(provider_id="prov-a", name="Provider A", config={"v": 1})
        repo.register_case_fixture(load_case_fixture("01"))

        first = repo.create_attempt(
            run_id=run.run_id,
            provider_id="prov-a",
            case_id="01",
            context_mode="code_only",
            base_commit="base1",
            head_commit="head1",
        )
        second = repo.create_attempt(
            run_id=run.run_id,
            provider_id="prov-a",
            case_id="01",
            context_mode="code_only",
            base_commit="base1",
            head_commit="head1",
        )
        assert second == first
        assert len(repo.list_attempts(run_id=run.run_id)) == 1

        # Distinct context_mode produces a distinct fingerprint and new attempt.
        different = repo.create_attempt(
            run_id=run.run_id,
            provider_id="prov-a",
            case_id="01",
            context_mode="with_snapshot",
            base_commit="base1",
            head_commit="head1",
        )
        assert different.attempt_id != first.attempt_id
        assert different.input_fingerprint != first.input_fingerprint
        assert len(repo.list_attempts(run_id=run.run_id)) == 2


def test_valid_and_invalid_state_transitions(tmp_path: Path) -> None:
    repo, conn = _setup_repo(tmp_path / "transitions.sqlite")
    with closing(conn):
        run = repo.create_run(config={"batch": "pilot"})
        repo.register_provider(provider_id="prov-a", name="Provider A")
        for cid in ("01", "02", "03", "04"):
            repo.register_case_fixture(load_case_fixture(cid))

        # Run transitions
        running_run = repo.transition_run_status(run.run_id, RunStatus.RUNNING)
        assert running_run.status == RunStatus.RUNNING
        interrupted_run = repo.transition_run_status(run.run_id, RunStatus.INTERRUPTED)
        assert interrupted_run.status == RunStatus.INTERRUPTED
        resumed_run = repo.transition_run_status(run.run_id, RunStatus.RUNNING)
        assert resumed_run.status == RunStatus.RUNNING

        # pending -> running -> completed
        a1 = repo.create_attempt(run_id=run.run_id, provider_id="prov-a", case_id="01")
        with pytest.raises(InvalidStateTransitionError):
            repo.complete_attempt(a1.attempt_id)  # cannot skip running
        # Sequential double-claim of running attempt must be rejected.
        a1 = repo.claim_attempt(a1.attempt_id, worker_id="w1")
        with pytest.raises(InvalidStateTransitionError):
            repo.claim_attempt(a1.attempt_id, worker_id="w2")

        a1 = repo.complete_attempt(a1.attempt_id, external_ref="pr#1")
        assert a1.status == AttemptStatus.COMPLETED
        assert a1.started_at is not None and a1.completed_at is not None

        # Terminal state cannot be re-claimed, failed, or retried.
        with pytest.raises(InvalidStateTransitionError):
            repo.claim_attempt(a1.attempt_id)
        with pytest.raises(InvalidStateTransitionError):
            repo.fail_attempt(a1.attempt_id, error_category="late", error_message="boom")
        with pytest.raises(InvalidStateTransitionError):
            repo.retry_attempt(a1.attempt_id)

        # pending -> running -> timed_out
        a2 = repo.create_attempt(run_id=run.run_id, provider_id="prov-a", case_id="02")
        repo.claim_attempt(a2.attempt_id)
        a2 = repo.timeout_attempt(a2.attempt_id)
        assert a2.status == AttemptStatus.TIMED_OUT

        # pending -> quota_stopped
        a3 = repo.create_attempt(run_id=run.run_id, provider_id="prov-a", case_id="03")
        a3 = repo.quota_stop_attempt(a3.attempt_id)
        assert a3.status == AttemptStatus.QUOTA_STOPPED

        # pending -> skipped
        a4 = repo.create_attempt(run_id=run.run_id, provider_id="prov-a", case_id="04")
        a4 = repo.skip_attempt(a4.attempt_id, reason="Manual exclusion")
        assert a4.status == AttemptStatus.SKIPPED
        with pytest.raises(InvalidStateTransitionError):
            repo.claim_attempt(a4.attempt_id)


def test_claiming_and_concurrent_workers_prevent_duplicate_claims(tmp_path: Path) -> None:
    db_path = tmp_path / "concurrent.sqlite"
    with closing(initialize_database(db_path)) as conn:
        repo = BenchmarkRepository(conn)
        run = repo.create_run(config={"batch": "concurrency"})
        repo.register_provider(provider_id="prov-a", name="Provider A")
        for fixture in discover_case_fixtures():
            repo.register_case_fixture(fixture)
            repo.create_attempt(
                run_id=run.run_id,
                provider_id="prov-a",
                case_id=fixture.case_id,
            )

    # Launch 4 threads simultaneously claiming from the 8 pending attempts.
    num_workers = 4
    barrier = threading.Barrier(num_workers)
    claimed_by_worker: list[list[str]] = [[] for _ in range(num_workers)]
    errors: list[Exception] = []

    def worker(idx: int) -> None:
        try:
            with closing(connect(db_path)) as worker_conn:
                worker_repo = BenchmarkRepository(worker_conn)
                barrier.wait(timeout=5.0)
                while True:
                    attempt = worker_repo.claim_next_pending_attempt(
                        run.run_id, worker_id=f"worker-{idx}"
                    )
                    if attempt is None:
                        break
                    claimed_by_worker[idx].append(attempt.attempt_id)
        except Exception as exc:  # pragma: no cover - surfaced in assertion
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(num_workers)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10.0)

    assert errors == []
    all_claimed = [aid for batch in claimed_by_worker for aid in batch]
    assert len(all_claimed) == 8
    assert len(set(all_claimed)) == 8


def test_concurrent_claim_same_attempt_id_allows_only_one_winner(tmp_path: Path) -> None:
    db_path = tmp_path / "same_attempt.sqlite"
    with closing(initialize_database(db_path)) as conn:
        repo = BenchmarkRepository(conn)
        run = repo.create_run(config={"batch": "race"})
        repo.register_provider(provider_id="prov-a", name="Provider A")
        repo.register_case_fixture(load_case_fixture("01"))
        attempt = repo.create_attempt(
            run_id=run.run_id, provider_id="prov-a", case_id="01"
        )

    barrier = threading.Barrier(2)
    winners: list[str] = []
    rejected: list[Exception] = []

    def racer(worker_id: str) -> None:
        with closing(connect(db_path)) as worker_conn:
            worker_repo = BenchmarkRepository(worker_conn)
            barrier.wait(timeout=5.0)
            try:
                claimed = worker_repo.claim_attempt(attempt.attempt_id, worker_id=worker_id)
                winners.append(claimed.attempt_id)
            except (InvalidStateTransitionError, ConflictError) as exc:
                rejected.append(exc)

    t1 = threading.Thread(target=racer, args=("w1",))
    t2 = threading.Thread(target=racer, args=("w2",))
    t1.start()
    t2.start()
    t1.join(timeout=5.0)
    t2.join(timeout=5.0)

    assert winners == [attempt.attempt_id]
    assert len(rejected) == 1


def test_multiple_artifacts_saved_and_preserved_across_retries(tmp_path: Path) -> None:
    repo, conn = _setup_repo(tmp_path / "artifacts.sqlite")
    with closing(conn):
        run = repo.create_run(config={"batch": "artifacts"})
        repo.register_provider(provider_id="greptile", name="Greptile")
        repo.register_case_fixture(load_case_fixture("03"))

        attempt1 = repo.create_attempt(
            run_id=run.run_id, provider_id="greptile", case_id="03"
        )
        repo.claim_attempt(attempt1.attempt_id)
        art_raw = repo.save_artifact(
            attempt_id=attempt1.attempt_id,
            content_type="text/plain",
            payload_text="502 Bad Gateway from provider",
            source_ref="webhook:deliv-1",
        )
        art_diag = repo.save_artifact(
            attempt_id=attempt1.attempt_id,
            content_type="application/json",
            payload_json={"status": 502, "attempt": 1},
            source_ref="http-trace:1",
        )
        attempt1_failed = repo.fail_attempt(
            attempt1.attempt_id,
            error_category="http_5xx",
            error_message="Provider returned 502 with ghp_1234567890abcdef123456",
        )
        assert "[REDACTED]" in (attempt1_failed.error_message or "")

        # Explicit retry creates attempt_number=2 and leaves attempt 1 + its artifacts intact.
        attempt2 = repo.retry_attempt(attempt1.attempt_id)
        assert attempt2.attempt_number == 2
        assert attempt2.status == AttemptStatus.PENDING

        # Cannot create duplicate concurrent pending retry while attempt2 is pending.
        with pytest.raises(ConflictError):
            repo.retry_attempt(attempt1.attempt_id)

        repo.claim_attempt(attempt2.attempt_id)
        art_success = repo.save_artifact(
            attempt_id=attempt2.attempt_id,
            content_type="application/json",
            payload_json={"comments": [{"line": 75, "body": "Remainder jobs dropped"}]},
            source_ref="pr-review:99",
        )
        repo.complete_attempt(attempt2.attempt_id, external_ref="pr-review:99")

        assert repo.list_artifacts(attempt1.attempt_id) == [art_raw, art_diag]
        assert repo.list_artifacts(attempt2.attempt_id) == [art_success]
        assert repo.get_attempt(attempt1.attempt_id).status == AttemptStatus.FAILED
        assert repo.get_attempt(attempt2.attempt_id).status == AttemptStatus.COMPLETED


def test_resume_run_preserves_completed_and_avoids_duplicates(tmp_path: Path) -> None:
    repo, conn = _setup_repo(tmp_path / "resume.sqlite")
    with closing(conn):
        run = repo.create_run(config={"batch": "resume"})
        repo.register_provider(provider_id="prov-a", name="Provider A")
        for cid in ("01", "02", "03", "04"):
            repo.register_case_fixture(load_case_fixture(cid))

        # 01 completed, 02 failed, 03 still running (simulated crash), 04 not created yet.
        a1 = repo.create_attempt(run_id=run.run_id, provider_id="prov-a", case_id="01")
        repo.claim_attempt(a1.attempt_id)
        repo.complete_attempt(a1.attempt_id)

        a2 = repo.create_attempt(run_id=run.run_id, provider_id="prov-a", case_id="02")
        repo.claim_attempt(a2.attempt_id)
        repo.fail_attempt(a2.attempt_id, error_category="network", error_message="reset")

        a3 = repo.create_attempt(run_id=run.run_id, provider_id="prov-a", case_id="03")
        repo.claim_attempt(a3.attempt_id)

        repo.transition_run_status(run.run_id, RunStatus.RUNNING)
        repo.transition_run_status(run.run_id, RunStatus.INTERRUPTED)

        plan1 = repo.resume_run(
            run.run_id,
            provider_ids=["prov-a"],
            case_ids=["01", "02", "03", "04"],
            retry_failed=False,
        )
        assert [a.case_id for a in plan1.completed_attempts] == ["01"]
        assert [a.case_id for a in plan1.terminal_incomplete_attempts] == ["02"]
        assert [a.case_id for a in plan1.interrupted_running_attempts] == ["03"]
        assert [a.case_id for a in plan1.pending_attempts] == ["04"]
        assert plan1.newly_created_count == 1

        # Resuming again does NOT duplicate 04 or 01.
        plan2 = repo.resume_run(
            run.run_id,
            provider_ids=["prov-a"],
            case_ids=["01", "02", "03", "04"],
            retry_failed=True,
        )
        assert [a.case_id for a in plan2.completed_attempts] == ["01"]
        assert [a.case_id for a in plan2.interrupted_running_attempts] == ["03"]
        assert sorted(a.case_id for a in plan2.pending_attempts) == ["02", "04"]
        assert plan2.newly_created_count == 1  # explicit retry for 02 only
        # 02 now has both attempt #1 (failed) and attempt #2 (pending).
        attempts_02 = repo.list_attempts(run_id=run.run_id, case_id="02")
        assert [(a.attempt_number, a.status) for a in attempts_02] == [
            (1, AttemptStatus.FAILED),
            (2, AttemptStatus.PENDING),
        ]


def test_invalid_references_and_malformed_inputs(tmp_path: Path) -> None:
    repo, conn = _setup_repo(tmp_path / "errors.sqlite")
    with closing(conn):
        run = repo.create_run(config={"batch": "errors"})
        disabled = repo.register_provider(
            provider_id="disabled-prov", name="Disabled", enabled=False
        )
        assert disabled.enabled is False
        repo.register_case_fixture(load_case_fixture("01"))

        with pytest.raises(NotFoundError):
            repo.get_run("missing-run")
        with pytest.raises(NotFoundError):
            repo.get_attempt("missing-attempt")
        with pytest.raises(NotFoundError):
            repo.create_attempt(run_id=run.run_id, provider_id="unknown", case_id="01")
        with pytest.raises(NotFoundError):
            repo.create_attempt(
                run_id=run.run_id, provider_id="disabled-prov", case_id="missing"
            )
        with pytest.raises(ValidationError, match="disabled"):
            repo.create_attempt(
                run_id=run.run_id, provider_id="disabled-prov", case_id="01"
            )
        with pytest.raises(ValidationError):
            repo.register_provider(provider_id="", name="Empty")
        with pytest.raises(ValidationError):
            repo.register_provider(
                provider_id="leaky", name="Leaky", config={"api_key": "nope"}
            )

        att = repo.create_attempt(
            run_id=run.run_id,
            provider_id="disabled-prov",
            case_id="01",
            allow_disabled_provider=True,
        )
        with pytest.raises(ValidationError):
            repo.save_artifact(attempt_id=att.attempt_id, content_type="text/plain")
        with pytest.raises(ValidationError):
            repo.save_artifact(
                attempt_id=att.attempt_id,
                content_type="text/plain",
                payload_text="a",
                payload_json={"a": 1},
            )


def test_minimal_cli_init_and_run_inspection(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    db_path = tmp_path / "cli_bench.sqlite"
    assert cli_main(["--db", str(db_path), "init", "--sync-cases"]) == 0
    init_out = json.loads(capsys.readouterr().out)
    assert init_out == {"schema_version": 1, "synced_cases": 8}

    with closing(connect(db_path)) as conn:
        repo = BenchmarkRepository(conn)
        run = repo.create_run(config={"batch": "cli"}, run_id="run_cli_1")
        repo.register_provider(provider_id="prov-a", name="Provider A")
        repo.create_attempt(run_id=run.run_id, provider_id="prov-a", case_id="01")

    assert cli_main(["--db", str(db_path), "list-runs"]) == 0
    runs_out = json.loads(capsys.readouterr().out)
    assert [r["run_id"] for r in runs_out] == ["run_cli_1"]

    assert cli_main(["--db", str(db_path), "inspect-run", "run_cli_1"]) == 0
    inspect_out = json.loads(capsys.readouterr().out)
    assert inspect_out["run"]["run_id"] == "run_cli_1"
    assert len(inspect_out["attempts"]) == 1

    assert cli_main(["--db", str(db_path), "inspect-run", "does-not-exist"]) == 1


def test_deterministic_ordering_with_identical_timestamps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixed_ts = "2026-12-03T12:00:00Z"
    monkeypatch.setattr("benchmark.repository.utc_now_iso", lambda: fixed_ts)

    repo, conn = _setup_repo(tmp_path / "same_ts.sqlite")
    with closing(conn):
        run1 = repo.create_run(config={"order": 1})
        run2 = repo.create_run(config={"order": 2})
        run3 = repo.create_run(config={"order": 3})
        assert [r.run_id for r in repo.list_runs()] == [run3.run_id, run2.run_id, run1.run_id]

        repo.register_provider(provider_id="prov-a", name="Provider A")
        for cid in ("01", "02", "03", "04"):
            repo.register_case_fixture(load_case_fixture(cid))

        created_ids = [
            repo.create_attempt(run_id=run1.run_id, provider_id="prov-a", case_id=cid).attempt_id
            for cid in ("01", "02", "03", "04")
        ]
        assert [a.attempt_id for a in repo.list_attempts(run_id=run1.run_id)] == created_ids

        claimed_ids = []
        while (claimed := repo.claim_next_pending_attempt(run1.run_id)) is not None:
            claimed_ids.append(claimed.attempt_id)
        assert claimed_ids == created_ids

        saved_artifacts = [
            repo.save_artifact(
                attempt_id=created_ids[0],
                content_type="text/plain",
                payload_text=f"payload-{i}",
            )
            for i in range(10)
        ]
        assert repo.list_artifacts(created_ids[0]) == saved_artifacts


def test_concurrent_identical_create_attempt_produces_single_record(tmp_path: Path) -> None:
    db_path = tmp_path / "concurrent_create.sqlite"
    with closing(initialize_database(db_path)) as conn:
        repo = BenchmarkRepository(conn)
        run = repo.create_run(config={"batch": "idempotent-race"})
        repo.register_provider(provider_id="prov-a", name="Provider A")
        repo.register_case_fixture(load_case_fixture("01"))

    num_workers = 4
    barrier = threading.Barrier(num_workers)
    results: list[str] = []
    errors: list[Exception] = []

    def creator() -> None:
        try:
            with closing(connect(db_path)) as worker_conn:
                worker_repo = BenchmarkRepository(worker_conn)
                barrier.wait(timeout=5.0)
                attempt = worker_repo.create_attempt(
                    run_id=run.run_id,
                    provider_id="prov-a",
                    case_id="01",
                    context_mode="code_only",
                )
                results.append(attempt.attempt_id)
        except Exception as exc:  # pragma: no cover - surfaced in assertion
            errors.append(exc)

    threads = [threading.Thread(target=creator) for _ in range(num_workers)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5.0)

    assert errors == []
    assert len(results) == num_workers
    assert len(set(results)) == 1
    with closing(connect(db_path)) as check_conn:
        assert len(BenchmarkRepository(check_conn).list_attempts(run_id=run.run_id)) == 1


@pytest.mark.parametrize(
    "terminal_status",
    [RunStatus.COMPLETED, RunStatus.FAILED, RunStatus.CANCELLED],
)
def test_create_attempt_rejected_on_terminal_runs(
    tmp_path: Path, terminal_status: RunStatus
) -> None:
    repo, conn = _setup_repo(tmp_path / f"terminal_{terminal_status.value}.sqlite")
    with closing(conn):
        run = repo.create_run(config={"batch": terminal_status.value})
        repo.register_provider(provider_id="prov-a", name="Provider A")
        repo.register_case_fixture(load_case_fixture("01"))

        if terminal_status in {RunStatus.COMPLETED, RunStatus.FAILED}:
            repo.transition_run_status(run.run_id, RunStatus.RUNNING)
        repo.transition_run_status(run.run_id, terminal_status)

        with pytest.raises(InvalidStateTransitionError):
            repo.create_attempt(run_id=run.run_id, provider_id="prov-a", case_id="01")


def test_resume_run_deduplicates_repeated_provider_and_case_ids(tmp_path: Path) -> None:
    repo, conn = _setup_repo(tmp_path / "resume_dedup.sqlite")
    with closing(conn):
        run = repo.create_run(config={"batch": "dedup"})
        repo.register_provider(provider_id="prov-a", name="Provider A")
        repo.register_provider(provider_id="prov-b", name="Provider B")
        for cid in ("01", "02"):
            repo.register_case_fixture(load_case_fixture(cid))

        # Pre-seed prov-a/01 as completed and prov-b/01 as pending.
        a_done = repo.create_attempt(run_id=run.run_id, provider_id="prov-a", case_id="01")
        repo.claim_attempt(a_done.attempt_id)
        repo.complete_attempt(a_done.attempt_id)
        a_pending = repo.create_attempt(run_id=run.run_id, provider_id="prov-b", case_id="01")

        plan = repo.resume_run(
            run.run_id,
            provider_ids=["prov-a", "prov-a", "prov-b", "prov-a"],
            case_ids=["01", "02", "01", "02"],
        )
        assert [a.attempt_id for a in plan.completed_attempts] == [a_done.attempt_id]
        assert [(a.provider_id, a.case_id) for a in plan.pending_attempts] == [
            ("prov-a", "02"),
            ("prov-b", "01"),
            ("prov-b", "02"),
        ]
        assert a_pending.attempt_id in [a.attempt_id for a in plan.pending_attempts]
        assert plan.newly_created_count == 2


def test_refs_reject_embedded_credentials(tmp_path: Path) -> None:
    repo, conn = _setup_repo(tmp_path / "refs.sqlite")
    with closing(conn):
        run = repo.create_run(config={"batch": "refs"})
        repo.register_provider(provider_id="prov-a", name="Provider A")
        repo.register_case_fixture(load_case_fixture("01"))

        with pytest.raises(ValidationError):
            repo.create_attempt(
                run_id=run.run_id,
                provider_id="prov-a",
                case_id="01",
                external_ref="https://user:secretPass@github.com/org/repo/pull/1",
            )

        att = repo.create_attempt(
            run_id=run.run_id,
            provider_id="prov-a",
            case_id="01",
            external_ref="https://github.com/org/repo/pull/1",
        )
        repo.claim_attempt(att.attempt_id)
        with pytest.raises(ValidationError):
            repo.save_artifact(
                attempt_id=att.attempt_id,
                content_type="text/plain",
                payload_text="review body",
                source_ref="https://x-access-token:ghs_secret123@github.com/org/repo",
            )


def test_case_fixture_validation_errors(tmp_path: Path) -> None:
    cases_dir = tmp_path / "cases"
    cases_dir.mkdir()

    with pytest.raises(NotFoundError):
        load_case_fixture("99", cases_dir=cases_dir)

    for bad_id in ("../01", "01/sub", "01\\sub", ".", "..", ""):
        with pytest.raises(ValidationError):
            load_case_fixture(bad_id, cases_dir=cases_dir)

    missing_patch_dir = cases_dir / "01"
    missing_patch_dir.mkdir()
    (missing_patch_dir / "title.txt").write_text("Valid title\n", encoding="utf-8")
    (missing_patch_dir / "body.md").write_text("Body\n", encoding="utf-8")
    with pytest.raises(ValidationError, match="change.patch"):
        load_case_fixture("01", cases_dir=cases_dir)

    empty_title_dir = cases_dir / "02"
    empty_title_dir.mkdir()
    (empty_title_dir / "title.txt").write_text("   \n", encoding="utf-8")
    (empty_title_dir / "body.md").write_text("Body\n", encoding="utf-8")
    (empty_title_dir / "change.patch").write_text("diff\n", encoding="utf-8")
    with pytest.raises(ValidationError, match="empty title.txt"):
        load_case_fixture("02", cases_dir=cases_dir)
