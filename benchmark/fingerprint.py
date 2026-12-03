"""Deterministic canonical JSON serialization and SHA-256 fingerprinting."""

from collections.abc import Mapping
import hashlib
import json
import re
from typing import Any

from benchmark.errors import ValidationError


ALWAYS_SENSITIVE_KEY_TOKENS = (
    "api_key",
    "apikey",
    "secret",
    "password",
    "passwd",
    "credential",
    "private_key",
    "authorization",
    "auth_header",
    "bearer",
)

SAFE_TOKEN_KEYS = frozenset(
    {
        "max_tokens",
        "max_input_tokens",
        "max_output_tokens",
        "context_tokens",
        "token_budget",
        "token_limit",
        "tokenizer",
    }
)

_GITHUB_APP_PERMISSION_PATHS = frozenset(
    {
        "review_observation.raw_payload.app.permissions",
        "review_observation.raw_payload.performed_via_github_app.permissions",
        "$.app.permissions",
        "$.performed_via_github_app.permissions",
    }
)

_GITHUB_APP_PERMISSION_LEVELS = frozenset({"read", "write", "admin"})

SENSITIVE_VALUE_PATTERNS = (
    re.compile(r"\bgh[pousr]_[A-Za-z0-9_]{16,}\b"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b"),
    re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._-]{16,}\b"),
    re.compile(r"(?i)\bbasic\s+[A-Za-z0-9+/=]{8,}\b"),
    re.compile(r"(?i)(?<=://)[^/\s:@]+:[^/\s@]+(?=@)"),
)


def _normalize_key(key: Any) -> str:
    if not isinstance(key, str):
        raise ValidationError(f"Configuration mapping keys must be strings, got {type(key).__name__}.")
    return key


def _canonical_key_name(key: str) -> str:
    snake = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", key)
    return snake.lower().replace("-", "_")


def _is_sensitive_key(key: str) -> bool:
    normalized = _canonical_key_name(key)
    if any(token in normalized for token in ALWAYS_SENSITIVE_KEY_TOKENS):
        return True
    if normalized in SAFE_TOKEN_KEYS:
        return False
    parts = [part for part in normalized.split("_") if part]
    return "token" in parts or "tokens" in parts or normalized.endswith("token")


def _is_allowed_github_app_permission_metadata(*, path: str, key: str, value: Any) -> bool:
    """Allow GitHub App permission ``secret_scanning_alerts`` only in verified permission metadata."""
    return (
        key == "secret_scanning_alerts"
        and path in _GITHUB_APP_PERMISSION_PATHS
        and isinstance(value, str)
        and value in _GITHUB_APP_PERMISSION_LEVELS
    )


def normalize_json_value(value: Any) -> Any:
    """Recursively convert Mapping/tuple containers to plain dict/list values."""
    if isinstance(value, Mapping):
        return {_normalize_key(k): normalize_json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [normalize_json_value(item) for item in value]
    return value


def assert_no_secrets(value: Any, *, path: str = "$") -> None:
    """Reject mappings or strings that appear to embed API keys or credentials."""
    if isinstance(value, Mapping):
        for raw_key, item in value.items():
            key = _normalize_key(raw_key)
            if _is_sensitive_key(key) and not _is_allowed_github_app_permission_metadata(
                path=path,
                key=key,
                value=item,
            ):
                raise ValidationError(
                    f"Refusing to persist or fingerprint sensitive key {key!r} at {path}."
                )
            assert_no_secrets(item, path=f"{path}.{key}")
        return
    if isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            assert_no_secrets(item, path=f"{path}[{index}]")
        return
    if isinstance(value, str):
        for pattern in SENSITIVE_VALUE_PATTERNS:
            if pattern.search(value):
                raise ValidationError(
                    f"Refusing to persist or fingerprint credential-like value at {path}."
                )


def sanitize_error_message(message: str) -> str:
    """Redact credential-like substrings before persisting error messages."""
    sanitized = message
    for pattern in SENSITIVE_VALUE_PATTERNS:
        sanitized = pattern.sub("[REDACTED]", sanitized)
    return sanitized


def canonical_json(value: Any) -> str:
    """Serialize JSON-compatible values deterministically with sorted keys and UTF-8 text."""
    normalized = normalize_json_value(value)
    try:
        return json.dumps(
            normalized,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
    except (TypeError, ValueError) as error:
        raise ValidationError(f"Value is not canonical-JSON serializable: {error}") from error


def sha256_hex(text: str) -> str:
    """Return the lowercase SHA-256 hex digest of a UTF-8 string."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def compute_run_fingerprint(config: Mapping[str, Any]) -> str:
    """Hash a benchmark run configuration deterministically.

    Contributing inputs:
    - All keys and values of ``config`` serialized as canonical JSON (sorted keys, UTF-8).
    Timestamps and random identifiers must not be placed in ``config``.
    """
    normalized_config = normalize_json_value(config)
    assert_no_secrets(normalized_config, path="run.config")
    return sha256_hex(canonical_json({"schema": "run-config-v1", "config": normalized_config}))


def compute_attempt_fingerprint(
    *,
    run_fingerprint: str,
    provider_id: str,
    provider_config: Mapping[str, Any],
    case_id: str,
    case_fingerprint: str | None,
    context_mode: str = "code_only",
    base_commit: str | None = None,
    head_commit: str | None = None,
    extra: Mapping[str, Any] | None = None,
) -> str:
    """Hash all deterministic inputs defining a provider-case attempt.

    Contributing inputs:
    - ``run_fingerprint`` (the canonical hash of the parent run's config)
    - ``provider_id`` and ``provider_config``
    - ``case_id`` and ``case_fingerprint``
    - ``context_mode`` (e.g., ``code_only`` vs ``with_snapshot``)
    - Optional ``base_commit`` and ``head_commit``
    - Optional ``extra`` deterministic input settings
    """
    normalized_provider_config = normalize_json_value(provider_config)
    assert_no_secrets(normalized_provider_config, path="provider.config")
    extra_dict = normalize_json_value(extra) if extra is not None else {}
    assert_no_secrets(extra_dict, path="attempt.extra")
    payload = {
        "schema": "attempt-input-v1",
        "run_fingerprint": run_fingerprint,
        "provider_id": provider_id,
        "provider_config": normalized_provider_config,
        "case_id": case_id,
        "case_fingerprint": case_fingerprint,
        "context_mode": context_mode,
        "base_commit": base_commit,
        "head_commit": head_commit,
        "extra": extra_dict,
    }
    return sha256_hex(canonical_json(payload))
