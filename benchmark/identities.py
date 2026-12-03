"""Configurable provider identity matching across GitHub review surfaces."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from benchmark.errors import ValidationError
from benchmark.models import IdentityClassification, Provider, ReviewSurface


def _as_str_frozenset(value: Any, *, field_name: str) -> frozenset[str]:
    if value is None:
        return frozenset()
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ValidationError(f"{field_name} must be a sequence of non-empty strings.")
    result: set[str] = set()
    for item in value:
        if not isinstance(item, str) or not item.strip():
            raise ValidationError(f"{field_name} entries must be non-empty strings.")
        result.add(item.strip().lower())
    return frozenset(result)


def _as_int_frozenset(value: Any, *, field_name: str) -> frozenset[int]:
    if value is None:
        return frozenset()
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ValidationError(f"{field_name} must be a sequence of positive integers.")
    result: set[int] = set()
    for item in value:
        if isinstance(item, bool) or not isinstance(item, int) or item <= 0:
            raise ValidationError(f"{field_name} entries must be positive integers.")
        result.add(item)
    return frozenset(result)


@dataclass(frozen=True)
class IdentityMatchResult:
    """Outcome of classifying one collected GitHub event or comment."""

    classification: IdentityClassification
    matched_provider_id: str | None


@dataclass(frozen=True)
class ProviderIdentityMatcher:
    """Matches GitHub reviews, comments, and check runs using configured provider metadata.

    Identities are never guessed or hardcoded per provider ID: matching relies strictly on
    values configured in ``providers.config_json`` (``bot_logins``, ``bot_user_ids``,
    ``app_slug`` / ``app_slugs``, and ``check_run_names``). Unknown or unmatched actors are
    classified conservatively without discarding observations.
    """

    provider_id: str
    bot_logins: frozenset[str]
    bot_user_ids: frozenset[int]
    app_slugs: frozenset[str]
    check_run_names: frozenset[str]
    placeholder_phrases: tuple[str, ...]

    @classmethod
    def from_provider(cls, provider: Provider) -> "ProviderIdentityMatcher":
        """Build a configured matcher from a persisted ``Provider`` record."""
        cfg = provider.config
        app_slugs = set(_as_str_frozenset(cfg.get("app_slugs"), field_name="provider.config.app_slugs"))
        single_slug = cfg.get("app_slug")
        if isinstance(single_slug, str) and single_slug.strip():
            app_slugs.add(single_slug.strip().lower())

        raw_placeholders = cfg.get("placeholder_phrases")
        placeholders: tuple[str, ...] = ()
        if raw_placeholders is not None:
            if isinstance(raw_placeholders, (str, bytes)) or not isinstance(raw_placeholders, Sequence):
                raise ValidationError(
                    "provider.config.placeholder_phrases must be a sequence of non-empty strings."
                )
            placeholders = tuple(
                str(item).strip().lower() for item in raw_placeholders if str(item).strip()
            )

        return cls(
            provider_id=provider.provider_id,
            bot_logins=_as_str_frozenset(cfg.get("bot_logins"), field_name="provider.config.bot_logins"),
            bot_user_ids=_as_int_frozenset(
                cfg.get("bot_user_ids"), field_name="provider.config.bot_user_ids"
            ),
            app_slugs=frozenset(app_slugs),
            check_run_names=_as_str_frozenset(
                cfg.get("check_run_names"), field_name="provider.config.check_run_names"
            ),
            placeholder_phrases=placeholders,
        )

    def is_placeholder_body(self, body: str) -> bool:
        """Return True when ``body`` matches a configured in-progress placeholder marker."""
        if not self.placeholder_phrases:
            return False
        lowered = body.strip().lower()
        return any(marker in lowered for marker in self.placeholder_phrases)

    def classify(
        self,
        *,
        surface: ReviewSurface,
        author_login: str | None = None,
        author_id: int | None = None,
        author_type: str | None = None,
        app_slug: str | None = None,
        check_run_name: str | None = None,
    ) -> IdentityMatchResult:
        """Classify an observation without ever dropping unmatched or unknown actors."""
        if surface == ReviewSurface.CHECK_RUN:
            slug_norm = app_slug.strip().lower() if isinstance(app_slug, str) and app_slug.strip() else None
            name_norm = (
                check_run_name.strip().lower()
                if isinstance(check_run_name, str) and check_run_name.strip()
                else None
            )
            if slug_norm is not None and slug_norm in self.app_slugs:
                return IdentityMatchResult(IdentityClassification.PROVIDER_APP, self.provider_id)
            if name_norm is not None and name_norm in self.check_run_names:
                return IdentityMatchResult(IdentityClassification.PROVIDER_APP, self.provider_id)
            if slug_norm is not None or name_norm is not None:
                return IdentityMatchResult(IdentityClassification.UNKNOWN_BOT, None)
            return IdentityMatchResult(IdentityClassification.UNKNOWN, None)

        login_norm = (
            author_login.strip().lower()
            if isinstance(author_login, str) and author_login.strip()
            else None
        )
        type_norm = (
            author_type.strip().lower()
            if isinstance(author_type, str) and author_type.strip()
            else None
        )

        if author_id is not None and author_id in self.bot_user_ids:
            return IdentityMatchResult(IdentityClassification.PROVIDER_BOT, self.provider_id)
        if login_norm is not None and login_norm in self.bot_logins:
            return IdentityMatchResult(IdentityClassification.PROVIDER_BOT, self.provider_id)

        if type_norm == "bot" or (login_norm is not None and login_norm.endswith("[bot]")):
            return IdentityMatchResult(IdentityClassification.UNKNOWN_BOT, None)
        if type_norm == "user" or login_norm is not None:
            return IdentityMatchResult(IdentityClassification.HUMAN, None)
        return IdentityMatchResult(IdentityClassification.UNKNOWN, None)
