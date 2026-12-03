"""Resumable review collection, first-response capture, and deterministic JSON export."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import sqlite3
import time
from typing import Any
import uuid

from benchmark.db import transaction, utc_now_iso
from benchmark.errors import (
    ConflictError,
    DatabaseError,
    NotFoundError,
    ValidationError,
)
from benchmark.fingerprint import assert_no_secrets, canonical_json, sha256_hex
from benchmark.github_client import (
    GitHubAPIError,
    GitHubCheckRun,
    GitHubClient,
    GitHubIssueComment,
    GitHubPullRequestReview,
    GitHubRateLimitError,
    GitHubReviewComment,
)
from benchmark.identities import ProviderIdentityMatcher
from benchmark.models import (
    AttemptStatus,
    CollectionCheckpoint,
    CollectionStatus,
    ContextMode,
    IdentityClassification,
    Provider,
    ProviderRepo,
    ProvisionedPR,
    RepoLifecycleState,
    ReviewAttempt,
    ReviewObservation,
    ReviewSurface,
    validate_repo_transition,
)
from benchmark.provisioner import BenchmarkProvisioner
from benchmark.repository import BenchmarkRepository


def _epoch_to_iso(epoch: float) -> str:
    return datetime.fromtimestamp(epoch, timezone.utc).isoformat().replace("+00:00", "Z")


def _row_to_checkpoint(row: sqlite3.Row) -> CollectionCheckpoint:
    return CollectionCheckpoint(
        attempt_id=row["attempt_id"],
        collection_status=CollectionStatus(row["collection_status"]),
        head_sha=row["head_sha"],
        check_run_id=int(row["check_run_id"]) if row["check_run_id"] is not None else None,
        check_conclusion=row["check_conclusion"],
        first_activity_at=row["first_activity_at"],
        provider_reported_completed_at=row["provider_reported_completed_at"],
        completion_detected_at=row["completion_detected_at"],
        last_signal_at=row["last_signal_at"],
        collection_cutoff_at=row["collection_cutoff_at"],
        last_polled_at=row["last_polled_at"],
        started_at=row["started_at"],
        started_at_epoch=(
            float(row["started_at_epoch"]) if row["started_at_epoch"] is not None else None
        ),
        settling_deadline_at=row["settling_deadline_at"],
        settling_deadline_epoch=(
            float(row["settling_deadline_epoch"])
            if row["settling_deadline_epoch"] is not None
            else None
        ),
        first_response_artifact_id=row["first_response_artifact_id"],
        review_count=int(row["review_count"]),
        inline_comment_count=int(row["inline_comment_count"]),
        issue_comment_count=int(row["issue_comment_count"]),
        unclassified_count=int(row["unclassified_count"]),
        last_error_category=row["last_error_category"],
        last_error_message=row["last_error_message"],
        updated_at=row["updated_at"],
    )


def _row_to_observation(row: sqlite3.Row) -> ReviewObservation:
    return ReviewObservation(
        observation_id=row["observation_id"],
        attempt_id=row["attempt_id"],
        surface=ReviewSurface(row["surface"]),
        external_id=row["external_id"],
        revision=int(row["revision"]),
        payload_sha256=row["payload_sha256"],
        is_update=bool(row["is_update"]),
        previous_observation_id=row["previous_observation_id"],
        is_after_first_response=bool(row["is_after_first_response"]),
        author_login=row["author_login"],
        author_id=int(row["author_id"]) if row["author_id"] is not None else None,
        author_type=row["author_type"],
        app_slug=row["app_slug"],
        identity_classification=IdentityClassification(row["identity_classification"]),
        matched_provider_id=row["matched_provider_id"],
        commit_sha_ref=row["commit_sha_ref"],
        provider_created_at=row["provider_created_at"],
        provider_updated_at=row["provider_updated_at"],
        collected_at=row["collected_at"],
        raw_payload=json.loads(row["raw_payload_json"]),
    )


@dataclass(frozen=True)
class _NormalizedSurfaceItem:
    surface: ReviewSurface
    external_id: str
    author_login: str | None
    author_id: int | None
    author_type: str | None
    app_slug: str | None
    check_run_name: str | None
    commit_sha_ref: str | None
    provider_created_at: str | None
    provider_updated_at: str | None
    raw_payload: dict[str, Any]


@dataclass(frozen=True)
class CollectionResult:
    """Result of one collection poll or bounded collection run."""

    checkpoint: CollectionCheckpoint
    observations: tuple[ReviewObservation, ...]
    new_observation_count: int
    updated_observation_count: int
    provider_responded: bool
    first_response_captured: bool


def _normalize_surface_items(
    *,
    reviews: Sequence[GitHubPullRequestReview],
    review_comments: Sequence[GitHubReviewComment],
    issue_comments: Sequence[GitHubIssueComment],
    check_runs: Sequence[GitHubCheckRun],
) -> list[_NormalizedSurfaceItem]:
    items: list[_NormalizedSurfaceItem] = []
    for review in reviews:
        items.append(
            _NormalizedSurfaceItem(
                surface=ReviewSurface.PR_REVIEW,
                external_id=str(review.review_id),
                author_login=review.user_login,
                author_id=review.user_id,
                author_type=review.user_type,
                app_slug=None,
                check_run_name=None,
                commit_sha_ref=review.commit_id,
                provider_created_at=review.submitted_at,
                provider_updated_at=review.submitted_at,
                raw_payload=review.raw_payload,
            )
        )
    for comment in review_comments:
        items.append(
            _NormalizedSurfaceItem(
                surface=ReviewSurface.REVIEW_COMMENT,
                external_id=str(comment.comment_id),
                author_login=comment.user_login,
                author_id=comment.user_id,
                author_type=comment.user_type,
                app_slug=None,
                check_run_name=None,
                commit_sha_ref=comment.commit_id,
                provider_created_at=comment.created_at,
                provider_updated_at=comment.updated_at or comment.created_at,
                raw_payload=comment.raw_payload,
            )
        )
    for comment in issue_comments:
        items.append(
            _NormalizedSurfaceItem(
                surface=ReviewSurface.ISSUE_COMMENT,
                external_id=str(comment.comment_id),
                author_login=comment.user_login,
                author_id=comment.user_id,
                author_type=comment.user_type,
                app_slug=None,
                check_run_name=None,
                commit_sha_ref=None,
                provider_created_at=comment.created_at,
                provider_updated_at=comment.updated_at or comment.created_at,
                raw_payload=comment.raw_payload,
            )
        )
    for check_run in check_runs:
        items.append(
            _NormalizedSurfaceItem(
                surface=ReviewSurface.CHECK_RUN,
                external_id=str(check_run.check_run_id),
                author_login=None,
                author_id=None,
                author_type=None,
                app_slug=check_run.app_slug,
                check_run_name=check_run.name,
                commit_sha_ref=check_run.head_sha,
                provider_created_at=check_run.started_at or check_run.completed_at,
                provider_updated_at=check_run.completed_at or check_run.started_at,
                raw_payload=check_run.raw_payload,
            )
        )
    items.sort(key=lambda i: (i.surface.value, i.external_id))
    return items


def _latest_observations_by_entity(
    observations: Sequence[ReviewObservation],
) -> list[ReviewObservation]:
    latest: dict[tuple[ReviewSurface, str], ReviewObservation] = {}
    for obs in observations:
        key = (obs.surface, obs.external_id)
        prev = latest.get(key)
        if prev is None or obs.revision > prev.revision:
            latest[key] = obs
    return sorted(
        latest.values(),
        key=lambda o: (o.surface.value, o.external_id, o.revision),
    )


def _evaluate_provider_completion(
    *,
    provider: Provider,
    head_sha: str,
    matcher: ProviderIdentityMatcher,
    observations: Sequence[ReviewObservation],
) -> tuple[bool, bool, str | None, str | None, int | None, str | None]:
    """Return ``(responded, complete, first_activity, reported_completed, check_run_id, conclusion)``."""
    latest = _latest_observations_by_entity(observations)
    provider_items = [
        obs
        for obs in latest
        if obs.matched_provider_id == provider.provider_id
        and (obs.commit_sha_ref is None or obs.commit_sha_ref == head_sha)
    ]
    if not provider_items:
        return False, False, None, None, None, None

    first_activity_candidates = [
        obs.provider_created_at or obs.collected_at
        for obs in observations
        if obs.matched_provider_id == provider.provider_id
        and (obs.commit_sha_ref is None or obs.commit_sha_ref == head_sha)
    ]
    first_activity = min(first_activity_candidates) if first_activity_candidates else None

    check_runs = [obs for obs in provider_items if obs.surface == ReviewSurface.CHECK_RUN]
    latest_check = check_runs[-1] if check_runs else None
    check_run_id = int(latest_check.external_id) if latest_check is not None else None
    check_conclusion = (
        str(latest_check.raw_payload["conclusion"])
        if latest_check is not None and latest_check.raw_payload.get("conclusion") is not None
        else None
    )

    has_active_check_run = any(
        str(obs.raw_payload.get("status") or "").lower() in {"queued", "in_progress", "pending", "waiting"}
        for obs in check_runs
    )
    completed_check_runs = [
        obs
        for obs in check_runs
        if str(obs.raw_payload.get("status") or "").lower() == "completed"
    ]

    has_substantive_comment_or_review = False
    submitted_timestamps: list[str] = []
    for obs in provider_items:
        if obs.surface == ReviewSurface.CHECK_RUN:
            completed_at = obs.raw_payload.get("completed_at")
            if isinstance(completed_at, str) and completed_at.strip():
                submitted_timestamps.append(completed_at.strip())
            continue
        if obs.surface == ReviewSurface.PR_REVIEW:
            state_val = str(obs.raw_payload.get("state") or "").upper()
            if state_val != "PENDING":
                has_substantive_comment_or_review = True
                submitted = obs.raw_payload.get("submitted_at")
                if isinstance(submitted, str) and submitted.strip():
                    submitted_timestamps.append(submitted.strip())
            continue
        body_text = str(obs.raw_payload.get("body") or "").strip()
        if body_text and not matcher.is_placeholder_body(body_text):
            has_substantive_comment_or_review = True

    if has_active_check_run:
        return True, False, first_activity, None, check_run_id, check_conclusion

    is_complete = bool(completed_check_runs) or has_substantive_comment_or_review
    reported_completed_at = max(submitted_timestamps) if (is_complete and submitted_timestamps) else None
    return (
        True,
        is_complete,
        first_activity,
        reported_completed_at,
        check_run_id,
        check_conclusion,
    )


class ReviewCollector:
    """Collects raw PR review surfaces, identifies providers, and captures first responses."""

    DEFAULT_TIMEOUT_SECONDS = 600.0
    DEFAULT_SETTLING_SECONDS = 30.0
    DEFAULT_POLL_INTERVAL_SECONDS = 5.0

    def __init__(
        self,
        conn: sqlite3.Connection,
        github: GitHubClient,
        *,
        clock_fn: Callable[[], float] | None = None,
        sleep_fn: Callable[[float], None] | None = None,
    ) -> None:
        self._conn = conn
        self._github = github
        self._repo = BenchmarkRepository(conn)
        self._provisioner = BenchmarkProvisioner(conn, github)
        self._clock: Callable[[], float] = clock_fn or time.time
        self._sleep: Callable[[float], None] = sleep_fn or time.sleep

    def get_checkpoint(self, attempt_id: str) -> CollectionCheckpoint | None:
        try:
            row = self._conn.execute(
                "SELECT * FROM collection_checkpoints WHERE attempt_id = ?",
                (attempt_id,),
            ).fetchone()
        except sqlite3.Error as error:
            raise DatabaseError(f"Failed to query collection_checkpoints: {error}") from error
        return _row_to_checkpoint(row) if row is not None else None

    def list_observations(self, attempt_id: str) -> list[ReviewObservation]:
        try:
            rows = self._conn.execute(
                """
                SELECT * FROM review_observations
                WHERE attempt_id = ?
                ORDER BY collected_at ASC, surface ASC, external_id ASC, revision ASC, rowid ASC
                """,
                (attempt_id,),
            ).fetchall()
        except sqlite3.Error as error:
            raise DatabaseError(f"Failed to query review_observations: {error}") from error
        return [_row_to_observation(row) for row in rows]

    def _require_provisioned_target(
        self, attempt_id: str
    ) -> tuple[ReviewAttempt, Provider, ProviderRepo, ProvisionedPR]:
        attempt = self._repo.get_attempt(attempt_id)
        provider = self._repo.get_provider(attempt.provider_id)
        repo_rec = self._provisioner.get_repo_for_attempt(attempt_id)
        if repo_rec is None:
            raise NotFoundError(f"No provisioned repository found for attempt {attempt_id!r}.")
        pr_rec = self._provisioner.get_pr_for_attempt(attempt_id)
        if pr_rec is None or pr_rec.pr_number is None:
            raise ValidationError(f"Attempt {attempt_id!r} does not have an opened PR yet.")
        return attempt, provider, repo_rec, pr_rec

    def _record_collection_error(
        self,
        attempt_id: str,
        *,
        head_sha: str,
        error: Exception,
        mark_terminal_error: bool = False,
    ) -> None:
        now_epoch = float(self._clock())
        now_iso = _epoch_to_iso(now_epoch)
        category = type(error).__name__
        message = str(error)
        with transaction(self._conn):
            existing = self.get_checkpoint(attempt_id)
            if existing is None:
                status = CollectionStatus.ERROR if mark_terminal_error else CollectionStatus.AWAITING_SIGNAL
                self._conn.execute(
                    """
                    INSERT INTO collection_checkpoints (
                        attempt_id, collection_status, head_sha, started_at, started_at_epoch,
                        last_polled_at, last_error_category, last_error_message, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        attempt_id,
                        status.value,
                        head_sha,
                        now_iso,
                        now_epoch,
                        now_iso,
                        category,
                        message,
                        now_iso,
                    ),
                )
            else:
                next_status = CollectionStatus.ERROR if mark_terminal_error else existing.collection_status
                self._conn.execute(
                    """
                    UPDATE collection_checkpoints
                    SET collection_status = ?, last_polled_at = ?, last_error_category = ?,
                        last_error_message = ?, updated_at = ?
                    WHERE attempt_id = ?
                    """,
                    (next_status.value, now_iso, category, message, now_iso, attempt_id),
                )

    def collect_once(
        self,
        attempt_id: str,
        *,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        settling_seconds: float = DEFAULT_SETTLING_SECONDS,
    ) -> CollectionResult:
        """Perform one paginated read-only sweep across all 4 GitHub PR surfaces."""
        if isinstance(timeout_seconds, bool) or timeout_seconds <= 0:
            raise ValidationError(f"timeout_seconds must be positive, got {timeout_seconds!r}.")
        if isinstance(settling_seconds, bool) or settling_seconds < 0:
            raise ValidationError(
                f"settling_seconds must be non-negative, got {settling_seconds!r}."
            )

        attempt, provider, repo_rec, pr_rec = self._require_provisioned_target(attempt_id)
        matcher = ProviderIdentityMatcher.from_provider(provider)
        assert pr_rec.pr_number is not None

        try:
            reviews = self._github.list_pr_reviews(repo_rec.full_name, pr_rec.pr_number)
            review_comments = self._github.list_pr_review_comments(
                repo_rec.full_name, pr_rec.pr_number
            )
            issue_comments = self._github.list_issue_comments(repo_rec.full_name, pr_rec.pr_number)
            check_runs = self._github.list_check_runs_for_ref(repo_rec.full_name, pr_rec.head_commit)
        except GitHubAPIError as exc:
            self._record_collection_error(attempt_id, head_sha=pr_rec.head_commit, error=exc)
            raise

        normalized = _normalize_surface_items(
            reviews=reviews,
            review_comments=review_comments,
            issue_comments=issue_comments,
            check_runs=check_runs,
        )

        now_epoch = float(self._clock())
        now_iso = _epoch_to_iso(now_epoch)

        with transaction(self._conn):
            existing_cp = self.get_checkpoint(attempt_id)
            if existing_cp is not None and existing_cp.head_sha and existing_cp.head_sha != pr_rec.head_commit:
                raise ConflictError(
                    f"Checkpoint head_sha {existing_cp.head_sha} does not match PR head {pr_rec.head_commit}."
                )

            started_at = existing_cp.started_at if existing_cp and existing_cp.started_at else now_iso
            started_epoch = (
                existing_cp.started_at_epoch
                if existing_cp is not None and existing_cp.started_at_epoch is not None
                else now_epoch
            )
            after_first_response = bool(
                existing_cp is not None and existing_cp.first_response_artifact_id is not None
            )

            prior_rows = self.list_observations(attempt_id)
            by_entity: dict[tuple[str, str], list[ReviewObservation]] = {}
            seen_hashes: set[tuple[str, str, str]] = set()
            for obs in prior_rows:
                by_entity.setdefault((obs.surface.value, obs.external_id), []).append(obs)
                seen_hashes.add((obs.surface.value, obs.external_id, obs.payload_sha256))

            new_count = 0
            update_count = 0
            provider_signal_changed = False
            signal_timestamps: list[str] = []

            for item in normalized:
                raw_canonical = canonical_json(item.raw_payload)
                assert_no_secrets(item.raw_payload, path="review_observation.raw_payload")
                payload_hash = sha256_hex(raw_canonical)
                dedup_key = (item.surface.value, item.external_id, payload_hash)
                if dedup_key in seen_hashes:
                    continue

                entity_history = by_entity.get((item.surface.value, item.external_id), [])
                if entity_history:
                    prev_obs = max(entity_history, key=lambda o: o.revision)
                    revision = prev_obs.revision + 1
                    is_update = True
                    previous_id: str | None = prev_obs.observation_id
                    update_count += 1
                else:
                    revision = 1
                    is_update = False
                    previous_id = None
                    new_count += 1

                match = matcher.classify(
                    surface=item.surface,
                    author_login=item.author_login,
                    author_id=item.author_id,
                    author_type=item.author_type,
                    app_slug=item.app_slug,
                    check_run_name=item.check_run_name,
                )

                obs_id = f"obs_{uuid.uuid4().hex}"
                self._conn.execute(
                    """
                    INSERT INTO review_observations (
                        observation_id, attempt_id, surface, external_id, revision,
                        payload_sha256, is_update, previous_observation_id,
                        is_after_first_response, author_login, author_id, author_type,
                        app_slug, identity_classification, matched_provider_id,
                        commit_sha_ref, provider_created_at, provider_updated_at,
                        collected_at, raw_payload_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        obs_id,
                        attempt_id,
                        item.surface.value,
                        item.external_id,
                        revision,
                        payload_hash,
                        int(is_update),
                        previous_id,
                        int(after_first_response),
                        item.author_login,
                        item.author_id,
                        item.author_type,
                        item.app_slug,
                        match.classification.value,
                        match.matched_provider_id,
                        item.commit_sha_ref,
                        item.provider_created_at,
                        item.provider_updated_at,
                        now_iso,
                        raw_canonical,
                    ),
                )
                seen_hashes.add(dedup_key)
                if match.matched_provider_id == provider.provider_id and (
                    item.commit_sha_ref is None or item.commit_sha_ref == pr_rec.head_commit
                ):
                    provider_signal_changed = True
                signal_timestamps.append(item.provider_updated_at or item.provider_created_at or now_iso)
                inserted_obs = ReviewObservation(
                    observation_id=obs_id,
                    attempt_id=attempt_id,
                    surface=item.surface,
                    external_id=item.external_id,
                    revision=revision,
                    payload_sha256=payload_hash,
                    is_update=is_update,
                    previous_observation_id=previous_id,
                    is_after_first_response=after_first_response,
                    author_login=item.author_login,
                    author_id=item.author_id,
                    author_type=item.author_type,
                    app_slug=item.app_slug,
                    identity_classification=match.classification,
                    matched_provider_id=match.matched_provider_id,
                    commit_sha_ref=item.commit_sha_ref,
                    provider_created_at=item.provider_created_at,
                    provider_updated_at=item.provider_updated_at,
                    collected_at=now_iso,
                    raw_payload=dict(item.raw_payload),
                )
                by_entity.setdefault((item.surface.value, item.external_id), []).append(inserted_obs)

            all_observations = self.list_observations(attempt_id)
            latest_entities = _latest_observations_by_entity(all_observations)
            review_count = sum(1 for o in latest_entities if o.surface == ReviewSurface.PR_REVIEW)
            inline_count = sum(1 for o in latest_entities if o.surface == ReviewSurface.REVIEW_COMMENT)
            issue_count = sum(1 for o in latest_entities if o.surface == ReviewSurface.ISSUE_COMMENT)
            unclassified_count = sum(1 for o in latest_entities if o.matched_provider_id is None)

            (
                responded,
                is_complete,
                detected_first_activity,
                reported_completed_at,
                check_run_id,
                check_conclusion,
            ) = _evaluate_provider_completion(
                provider=provider,
                head_sha=pr_rec.head_commit,
                matcher=matcher,
                observations=all_observations,
            )

            first_activity_at = (
                existing_cp.first_activity_at
                if existing_cp is not None and existing_cp.first_activity_at is not None
                else detected_first_activity
            )
            provider_reported_completed_at = (
                existing_cp.provider_reported_completed_at
                if existing_cp is not None and existing_cp.provider_reported_completed_at is not None
                else reported_completed_at
            )
            completion_detected_at = (
                existing_cp.completion_detected_at
                if is_complete
                and existing_cp is not None
                and existing_cp.completion_detected_at is not None
                else (now_iso if is_complete else None)
            )
            last_signal_at = (
                max(signal_timestamps)
                if signal_timestamps
                else (existing_cp.last_signal_at if existing_cp is not None else None)
            )

            first_response_artifact_id = (
                existing_cp.first_response_artifact_id if existing_cp is not None else None
            )
            collection_cutoff_at = (
                existing_cp.collection_cutoff_at if existing_cp is not None else None
            )
            settling_deadline_epoch = (
                existing_cp.settling_deadline_epoch if existing_cp is not None else None
            )
            settling_deadline_at = (
                existing_cp.settling_deadline_at if existing_cp is not None else None
            )
            captured_now = False
            timed_out = False

            if first_response_artifact_id is not None:
                collection_status = (
                    existing_cp.collection_status
                    if existing_cp is not None
                    else CollectionStatus.CAPTURED
                )
            elif not is_complete:
                settling_deadline_epoch = None
                settling_deadline_at = None
                if (now_epoch - started_epoch) >= timeout_seconds:
                    collection_status = CollectionStatus.TIMED_OUT
                    timed_out = True
                elif responded:
                    collection_status = CollectionStatus.SETTLING
                else:
                    collection_status = CollectionStatus.AWAITING_SIGNAL
            else:
                if (now_epoch - started_epoch) > timeout_seconds:
                    collection_status = CollectionStatus.TIMED_OUT
                    timed_out = True
                elif settling_seconds == 0:
                    should_freeze = True
                elif settling_deadline_epoch is None:
                    # Provider just appeared complete; start settling timer (unless hard timeout reached).
                    settling_deadline_epoch = now_epoch + float(settling_seconds)
                    settling_deadline_at = _epoch_to_iso(settling_deadline_epoch)
                    should_freeze = False
                elif now_epoch < settling_deadline_epoch:
                    # Inside active settling window: reset timer whenever new/edited provider output arrives.
                    if provider_signal_changed:
                        settling_deadline_epoch = now_epoch + float(settling_seconds)
                        settling_deadline_at = _epoch_to_iso(settling_deadline_epoch)
                    should_freeze = False
                else:
                    # Settling timer expired; this final complete sweep succeeded -> freeze artifact.
                    should_freeze = True

                if timed_out:
                    pass
                elif not should_freeze:
                    if (now_epoch - started_epoch) >= timeout_seconds:
                        collection_status = CollectionStatus.TIMED_OUT
                    else:
                        collection_status = CollectionStatus.SETTLING
                else:
                    initial_obs = [obs for obs in all_observations if not obs.is_after_first_response]
                    bundle_payload = {
                        "schema": "first-response-bundle-v1",
                        "attempt_id": attempt.attempt_id,
                        "run_id": attempt.run_id,
                        "provider_id": provider.provider_id,
                        "case_id": attempt.case_id,
                        "context_mode": repo_rec.context_mode.value,
                        "repo_full_name": repo_rec.full_name,
                        "pr_number": pr_rec.pr_number,
                        "pr_url": pr_rec.pr_url,
                        "head_sha": pr_rec.head_commit,
                        "first_activity_at": first_activity_at,
                        "provider_reported_completed_at": provider_reported_completed_at,
                        "completion_detected_at": completion_detected_at,
                        "collection_cutoff_at": now_iso,
                        "observations": [
                            {
                                "observation_id": obs.observation_id,
                                "surface": obs.surface.value,
                                "external_id": obs.external_id,
                                "revision": obs.revision,
                                "payload_sha256": obs.payload_sha256,
                                "identity_classification": obs.identity_classification.value,
                                "matched_provider_id": obs.matched_provider_id,
                                "commit_sha_ref": obs.commit_sha_ref,
                                "provider_created_at": obs.provider_created_at,
                                "provider_updated_at": obs.provider_updated_at,
                                "collected_at": obs.collected_at,
                                "raw_payload": obs.raw_payload,
                            }
                            for obs in initial_obs
                        ],
                    }
                    artifact = self._repo.save_artifact(
                        attempt_id=attempt.attempt_id,
                        content_type="provider_first_response_bundle.v1",
                        payload_json=bundle_payload,
                        source_ref=pr_rec.pr_url,
                        metadata={
                            "context_mode": repo_rec.context_mode.value,
                            "head_sha": pr_rec.head_commit,
                            "observation_count": len(initial_obs),
                        },
                    )
                    first_response_artifact_id = artifact.artifact_id
                    collection_cutoff_at = now_iso
                    collection_status = CollectionStatus.CAPTURED
                    captured_now = True

                    if repo_rec.lifecycle_state == RepoLifecycleState.PR_OPENED:
                        validate_repo_transition(repo_rec.lifecycle_state, RepoLifecycleState.COLLECTED)
                        self._provisioner._update_repo_state(
                            repo_rec.repo_id, RepoLifecycleState.COLLECTED
                        )

            if existing_cp is None:
                self._conn.execute(
                    """
                    INSERT INTO collection_checkpoints (
                        attempt_id, collection_status, head_sha, check_run_id, check_conclusion,
                        first_activity_at, provider_reported_completed_at, completion_detected_at,
                        last_signal_at, collection_cutoff_at, last_polled_at, started_at,
                        started_at_epoch, settling_deadline_at, settling_deadline_epoch,
                        first_response_artifact_id, review_count,
                        inline_comment_count, issue_comment_count, unclassified_count,
                        last_error_category, last_error_message, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        attempt_id,
                        collection_status.value,
                        pr_rec.head_commit,
                        check_run_id,
                        check_conclusion,
                        first_activity_at,
                        provider_reported_completed_at,
                        completion_detected_at,
                        last_signal_at,
                        collection_cutoff_at,
                        now_iso,
                        started_at,
                        started_epoch,
                        settling_deadline_at,
                        settling_deadline_epoch,
                        first_response_artifact_id,
                        review_count,
                        inline_count,
                        issue_count,
                        unclassified_count,
                        None,
                        None,
                        now_iso,
                    ),
                )
            else:
                self._conn.execute(
                    """
                    UPDATE collection_checkpoints
                    SET collection_status = ?, head_sha = ?, check_run_id = ?, check_conclusion = ?,
                        first_activity_at = ?, provider_reported_completed_at = ?,
                        completion_detected_at = ?, last_signal_at = ?, collection_cutoff_at = ?,
                        last_polled_at = ?, started_at = ?, started_at_epoch = ?,
                        settling_deadline_at = ?, settling_deadline_epoch = ?,
                        first_response_artifact_id = ?, review_count = ?, inline_comment_count = ?,
                        issue_comment_count = ?, unclassified_count = ?,
                        last_error_category = NULL, last_error_message = NULL, updated_at = ?
                    WHERE attempt_id = ?
                    """,
                    (
                        collection_status.value,
                        pr_rec.head_commit,
                        check_run_id,
                        check_conclusion,
                        first_activity_at,
                        provider_reported_completed_at,
                        completion_detected_at,
                        last_signal_at,
                        collection_cutoff_at,
                        now_iso,
                        started_at,
                        started_epoch,
                        settling_deadline_at,
                        settling_deadline_epoch,
                        first_response_artifact_id,
                        review_count,
                        inline_count,
                        issue_count,
                        unclassified_count,
                        now_iso,
                        attempt_id,
                    ),
                )

            saved_cp = self.get_checkpoint(attempt_id)
            assert saved_cp is not None
            return CollectionResult(
                checkpoint=saved_cp,
                observations=tuple(all_observations),
                new_observation_count=new_count,
                updated_observation_count=update_count,
                provider_responded=responded,
                first_response_captured=captured_now,
            )

    def collect_until_complete(
        self,
        attempt_id: str,
        *,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        settling_seconds: float = DEFAULT_SETTLING_SECONDS,
        poll_interval_seconds: float = DEFAULT_POLL_INTERVAL_SECONDS,
        max_polls: int | None = None,
        max_consecutive_errors: int = 3,
        finalize_attempt: bool = False,
    ) -> CollectionResult:
        """Poll read-only until first response is captured, timed out, or interrupted."""
        if isinstance(poll_interval_seconds, bool) or poll_interval_seconds < 0:
            raise ValidationError("poll_interval_seconds must be non-negative.")
        if max_polls is not None and (isinstance(max_polls, bool) or max_polls < 1):
            raise ValidationError("max_polls must be a positive integer.")

        consecutive_errors = 0
        polls = 0
        last_result: CollectionResult | None = None

        while max_polls is None or polls < max_polls:
            polls += 1
            try:
                last_result = self.collect_once(
                    attempt_id,
                    timeout_seconds=timeout_seconds,
                    settling_seconds=settling_seconds,
                )
                consecutive_errors = 0
            except GitHubAPIError as exc:
                consecutive_errors += 1
                if not exc.retryable or consecutive_errors >= max_consecutive_errors:
                    pr_rec = self._provisioner.get_pr_for_attempt(attempt_id)
                    if pr_rec is not None:
                        self._record_collection_error(
                            attempt_id,
                            head_sha=pr_rec.head_commit,
                            error=exc,
                            mark_terminal_error=False,
                        )
                    raise
                delay = (
                    exc.retry_after_seconds
                    if isinstance(exc, GitHubRateLimitError) and exc.retry_after_seconds is not None
                    else poll_interval_seconds
                )
                self._sleep(delay)
                continue

            status = last_result.checkpoint.collection_status
            if status in {
                CollectionStatus.CAPTURED,
                CollectionStatus.TIMED_OUT,
                CollectionStatus.QUOTA_STOPPED,
                CollectionStatus.ERROR,
            }:
                if finalize_attempt:
                    attempt = self._repo.get_attempt(attempt_id)
                    if attempt.status == AttemptStatus.RUNNING:
                        if status == CollectionStatus.CAPTURED:
                            self._repo.complete_attempt(
                                attempt_id,
                                metadata={"first_response_artifact_id": last_result.checkpoint.first_response_artifact_id},
                            )
                        elif status == CollectionStatus.TIMED_OUT:
                            self._repo.timeout_attempt(
                                attempt_id,
                                error_message=f"Collection timed out after {timeout_seconds}s.",
                            )
                return last_result

            if max_polls is not None and polls >= max_polls:
                break
            sleep_for = poll_interval_seconds
            cp = last_result.checkpoint
            current_epoch = float(self._clock())
            if cp.started_at_epoch is not None:
                sleep_for = min(
                    sleep_for, max(0.0, (cp.started_at_epoch + timeout_seconds) - current_epoch)
                )
            if cp.settling_deadline_epoch is not None:
                sleep_for = min(sleep_for, max(0.0, cp.settling_deadline_epoch - current_epoch))
            self._sleep(sleep_for)

        assert last_result is not None
        return last_result


def _observation_to_export_dict(obs: ReviewObservation) -> dict[str, Any]:
    return {
        "observation_id": obs.observation_id,
        "surface": obs.surface.value,
        "external_id": obs.external_id,
        "revision": obs.revision,
        "is_update": obs.is_update,
        "previous_observation_id": obs.previous_observation_id,
        "is_after_first_response": obs.is_after_first_response,
        "payload_sha256": obs.payload_sha256,
        "identity_classification": obs.identity_classification.value,
        "matched_provider_id": obs.matched_provider_id,
        "author_login": obs.author_login,
        "author_id": obs.author_id,
        "author_type": obs.author_type,
        "app_slug": obs.app_slug,
        "commit_sha_ref": obs.commit_sha_ref,
        "provider_created_at": obs.provider_created_at,
        "provider_updated_at": obs.provider_updated_at,
        "collected_at": obs.collected_at,
        "raw_payload": obs.raw_payload,
    }


def export_attempt_results(conn: sqlite3.Connection, attempt_id: str) -> dict[str, Any]:
    """Export one attempt's collected observations and first-response artifact deterministically."""
    repo = BenchmarkRepository(conn)
    attempt = repo.get_attempt(attempt_id)
    prov_repo_row = conn.execute(
        "SELECT * FROM provider_repos WHERE attempt_id = ?", (attempt_id,)
    ).fetchone()
    pr_row = conn.execute(
        "SELECT * FROM provisioned_prs WHERE attempt_id = ?", (attempt_id,)
    ).fetchone()
    cp_row = conn.execute(
        "SELECT * FROM collection_checkpoints WHERE attempt_id = ?", (attempt_id,)
    ).fetchone()
    obs_rows = conn.execute(
        """
        SELECT * FROM review_observations
        WHERE attempt_id = ?
        ORDER BY surface ASC, external_id ASC, revision ASC, rowid ASC
        """,
        (attempt_id,),
    ).fetchall()

    observations = [_row_to_observation(r) for r in obs_rows]
    first_artifact_payload: dict[str, Any] | None = None
    first_artifact_meta: dict[str, Any] | None = None
    if cp_row is not None and cp_row["first_response_artifact_id"] is not None:
        artifact = repo.get_artifact(cp_row["first_response_artifact_id"])
        first_artifact_meta = {
            "artifact_id": artifact.artifact_id,
            "content_type": artifact.content_type,
            "payload_sha256": artifact.payload_sha256,
            "captured_at": artifact.captured_at,
            "source_ref": artifact.source_ref,
        }
        first_artifact_payload = json.loads(artifact.payload_text)

    context_mode = prov_repo_row["context_mode"] if prov_repo_row is not None else None
    surfaces_present = sorted({obs.surface.value for obs in observations})

    return {
        "attempt_id": attempt.attempt_id,
        "attempt_number": attempt.attempt_number,
        "attempt_status": attempt.status.value,
        "run_id": attempt.run_id,
        "provider_id": attempt.provider_id,
        "case_id": attempt.case_id,
        "context_mode": context_mode,
        "repo": (
            {
                "full_name": prov_repo_row["full_name"],
                "lifecycle_state": prov_repo_row["lifecycle_state"],
                "base_commit": prov_repo_row["base_commit"],
            }
            if prov_repo_row is not None
            else None
        ),
        "pr": (
            {
                "number": int(pr_row["pr_number"]) if pr_row["pr_number"] is not None else None,
                "url": pr_row["pr_url"],
                "branch_name": pr_row["branch_name"],
                "base_commit": pr_row["base_commit"],
                "head_commit": pr_row["head_commit"],
                "pr_state": pr_row["pr_state"],
            }
            if pr_row is not None
            else None
        ),
        "timestamps": {
            "started_at": cp_row["started_at"] if cp_row is not None else None,
            "first_activity_at": cp_row["first_activity_at"] if cp_row is not None else None,
            "provider_reported_completed_at": (
                cp_row["provider_reported_completed_at"] if cp_row is not None else None
            ),
            "completion_detected_at": (
                cp_row["completion_detected_at"] if cp_row is not None else None
            ),
            "settling_deadline_at": (
                cp_row["settling_deadline_at"] if cp_row is not None else None
            ),
            "collection_cutoff_at": cp_row["collection_cutoff_at"] if cp_row is not None else None,
            "last_signal_at": cp_row["last_signal_at"] if cp_row is not None else None,
            "last_polled_at": cp_row["last_polled_at"] if cp_row is not None else None,
        },
        "collection_status": cp_row["collection_status"] if cp_row is not None else None,
        "surfaces_present": surfaces_present,
        "first_response_artifact": first_artifact_meta,
        "first_response_bundle": first_artifact_payload,
        "observations": [_observation_to_export_dict(obs) for obs in observations],
        "post_first_response_updates": [
            _observation_to_export_dict(obs) for obs in observations if obs.is_after_first_response
        ],
    }


def export_run_results(
    conn: sqlite3.Connection,
    *,
    run_id: str,
    context_mode: ContextMode | str | None = None,
    provider_ids: Sequence[str] | None = None,
    exclude_statuses: Sequence[AttemptStatus | str] | None = None,
) -> dict[str, Any]:
    """Export deterministic run results strictly partitioned by experimental context mode.

    ``code_only``, ``shared_evidence``, and ``infrastructure_aware`` datasets are never mixed,
    and ``infrastructure_aware`` records remain isolated from cross-provider comparisons.
    Optional ``provider_ids`` and ``exclude_statuses`` filters omit non-selected attempts
    while transparently disclosing every excluded attempt in ``export_filters``.
    """
    repo = BenchmarkRepository(conn)
    run = repo.get_run(run_id)
    target_mode: ContextMode | None = None
    if context_mode is not None:
        target_mode = (
            context_mode
            if isinstance(context_mode, ContextMode)
            else ContextMode(str(context_mode))
        )

    target_providers: frozenset[str] | None = None
    if provider_ids is not None:
        if isinstance(provider_ids, (str, bytes)):
            raise ValidationError("provider_ids must be a sequence of provider IDs.")
        cleaned_providers: set[str] = set()
        for pid in provider_ids:
            if not isinstance(pid, str) or not pid.strip():
                raise ValidationError("provider_ids entries must be non-empty strings.")
            cleaned_providers.add(pid.strip())
        target_providers = frozenset(cleaned_providers)

    excluded_status_set: frozenset[AttemptStatus] | None = None
    if exclude_statuses is not None:
        if isinstance(exclude_statuses, (str, bytes)):
            raise ValidationError("exclude_statuses must be a sequence of AttemptStatus values.")
        cleaned_statuses: set[AttemptStatus] = set()
        for raw_status in exclude_statuses:
            try:
                status_val = (
                    raw_status
                    if isinstance(raw_status, AttemptStatus)
                    else AttemptStatus(str(raw_status))
                )
            except ValueError as error:
                raise ValidationError(f"Invalid attempt status filter: {raw_status!r}.") from error
            cleaned_statuses.add(status_val)
        excluded_status_set = frozenset(cleaned_statuses)

    attempts = repo.list_attempts(run_id=run_id)
    attempts.sort(key=lambda a: (a.provider_id, a.case_id, a.attempt_number, a.attempt_id))

    code_only_items: list[dict[str, Any]] = []
    shared_evidence_items: list[dict[str, Any]] = []
    infrastructure_aware_items: list[dict[str, Any]] = []
    unprovisioned_items: list[dict[str, Any]] = []
    excluded_attempts: list[dict[str, Any]] = []

    for attempt in attempts:
        record = export_attempt_results(conn, attempt.attempt_id)
        rec_mode = record["context_mode"]
        if target_mode is not None and rec_mode != target_mode.value:
            continue
        exclusion_reason: str | None = None
        if target_providers is not None and attempt.provider_id not in target_providers:
            exclusion_reason = "provider_filtered"
        elif excluded_status_set is not None and attempt.status in excluded_status_set:
            exclusion_reason = f"status_excluded:{attempt.status.value}"
        if exclusion_reason is not None:
            excluded_attempts.append(
                {
                    "attempt_id": attempt.attempt_id,
                    "provider_id": attempt.provider_id,
                    "case_id": attempt.case_id,
                    "attempt_number": attempt.attempt_number,
                    "attempt_status": attempt.status.value,
                    "context_mode": rec_mode,
                    "error_category": attempt.error_category,
                    "error_message": attempt.error_message,
                    "reason": exclusion_reason,
                }
            )
            continue
        if rec_mode == ContextMode.CODE_ONLY.value:
            code_only_items.append(record)
        elif rec_mode == ContextMode.SHARED_EVIDENCE.value:
            shared_evidence_items.append(record)
        elif rec_mode == ContextMode.INFRASTRUCTURE_AWARE.value:
            infrastructure_aware_items.append(record)
        else:
            unprovisioned_items.append(record)

    result: dict[str, Any] = {
        "schema": "benchmark-review-export-v1",
        "run_id": run.run_id,
        "run_status": run.status.value,
        "config_fingerprint": run.config_fingerprint,
        "filtered_context_mode": target_mode.value if target_mode is not None else None,
        "cross_provider_datasets": {
            "code_only": code_only_items,
            "shared_evidence": shared_evidence_items,
        },
        "isolated_exploratory_tracks": {
            "infrastructure_aware": infrastructure_aware_items,
        },
    }
    if target_providers is not None or excluded_status_set is not None:
        result["export_filters"] = {
            "included_providers": sorted(target_providers) if target_providers is not None else None,
            "excluded_statuses": (
                sorted(s.value for s in excluded_status_set)
                if excluded_status_set is not None
                else None
            ),
            "included_provider_count": len(
                {
                    item["provider_id"]
                    for item in (code_only_items + shared_evidence_items + infrastructure_aware_items)
                }
            ),
            "excluded_attempts": excluded_attempts,
            "is_partial_provider_comparison": bool(excluded_attempts),
        }
    if unprovisioned_items:
        result["unprovisioned_attempts"] = unprovisioned_items
    return result
