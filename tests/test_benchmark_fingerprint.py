"""Tests for deterministic canonical JSON serialization and SHA-256 fingerprinting."""

from collections.abc import Iterator, Mapping
import math
from types import MappingProxyType

import pytest

from benchmark.errors import ValidationError
from benchmark.fingerprint import (
    assert_no_secrets,
    canonical_json,
    compute_attempt_fingerprint,
    compute_run_fingerprint,
    sanitize_error_message,
    sha256_hex,
)


class _CustomMapping(Mapping[str, object]):
    def __init__(self, data: dict[str, object]) -> None:
        self._data = data

    def __getitem__(self, key: str) -> object:
        return self._data[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)


def test_canonical_json_normalizes_key_order_and_utf8() -> None:
    a = {"b": 2, "a": {"z": "café", "x": [1, 2]}}
    b = {"a": {"x": [1, 2], "z": "café"}, "b": 2}
    assert canonical_json(a) == canonical_json(b)
    assert sha256_hex(canonical_json(a)) == sha256_hex(canonical_json(b))


def test_canonical_json_normalizes_nested_mapping_proxy_and_custom_mapping() -> None:
    nested = MappingProxyType(
        {
            "z": _CustomMapping({"b": 2, "a": "café"}),
            "a": (1, MappingProxyType({"y": True, "x": False})),
        }
    )
    plain = {
        "a": [1, {"x": False, "y": True}],
        "z": {"a": "café", "b": 2},
    }
    assert canonical_json(nested) == canonical_json(plain)
    assert compute_run_fingerprint(nested) == compute_run_fingerprint(plain)


def test_canonical_json_rejects_nan_infinity_and_non_serializable_values() -> None:
    with pytest.raises(ValidationError):
        canonical_json({"x": math.nan})
    with pytest.raises(ValidationError):
        canonical_json({"x": math.inf})
    with pytest.raises(ValidationError):
        canonical_json({"x": -math.inf})
    with pytest.raises(ValidationError):
        canonical_json({"x": MappingProxyType({"nested": object()})})


def test_run_and_attempt_fingerprints_are_deterministic_and_sensitive_to_inputs() -> None:
    fp1 = compute_run_fingerprint({"cases": ["01", "02"], "window_sec": 300})
    fp2 = compute_run_fingerprint({"window_sec": 300, "cases": ["01", "02"]})
    fp3 = compute_run_fingerprint({"window_sec": 600, "cases": ["01", "02"]})

    assert fp1 == fp2
    assert len(fp1) == 64
    assert fp1 != fp3

    att1 = compute_attempt_fingerprint(
        run_fingerprint=fp1,
        provider_id="coderabbit",
        provider_config={"model": "default", "strict": True},
        case_id="04",
        case_fingerprint="casehash",
        context_mode="with_snapshot",
        base_commit="base123",
        head_commit="head456",
    )
    att2 = compute_attempt_fingerprint(
        run_fingerprint=fp1,
        provider_id="coderabbit",
        provider_config={"strict": True, "model": "default"},
        case_id="04",
        case_fingerprint="casehash",
        context_mode="with_snapshot",
        base_commit="base123",
        head_commit="head456",
    )
    att3 = compute_attempt_fingerprint(
        run_fingerprint=fp1,
        provider_id="coderabbit",
        provider_config={"strict": True, "model": "default"},
        case_id="04",
        case_fingerprint="casehash",
        context_mode="code_only",
        base_commit="base123",
        head_commit="head456",
    )
    assert att1 == att2
    assert att1 != att3


@pytest.mark.parametrize(
    "safe_key",
    [
        "max_tokens",
        "max_input_tokens",
        "max_output_tokens",
        "context_tokens",
        "token_budget",
        "token_limit",
        "tokenizer",
        "maxTokens",
    ],
)
def test_fingerprinting_allows_non_secret_token_configuration_keys(safe_key: str) -> None:
    fp = compute_run_fingerprint({safe_key: 4096})
    assert len(fp) == 64


@pytest.mark.parametrize(
    "bad_config",
    [
        {"api_key": "value"},
        {"nested": {"GITHUB_TOKEN": "abc"}},
        {"auth_header": "Bearer xyz"},
        {"auth_token": "abc"},
        {"access_token": "abc"},
        {"api_token": "abc"},
        {"refresh_token": "abc"},
        {"oauth_token": "abc"},
        {"github_token": "abc"},
        {"session_token": "abc"},
        {"id_token": "abc"},
        {"pat_token": "abc"},
        {"accessToken": "abc"},
        {"note": "ghp_1234567890abcdef1234567890"},
        {"url": "https://user:password@github.com/org/repo.git"},
        {"header": "Authorization: Basic dXNlcjpwYXNz"},
    ],
)
def test_fingerprinting_rejects_credentials_and_secret_keys(
    bad_config: dict[str, object],
) -> None:
    with pytest.raises(ValidationError):
        compute_run_fingerprint(bad_config)


def test_sanitize_error_message_redacts_secrets_and_preserves_ordinary_text() -> None:
    raw = (
        "PR https://github.com/org/repo/pull/1 failed with Basic HTTP 200 mismatch; "
        "clone https://x-access-token:superSecret123@github.com/org/repo.git "
        "Authorization: Basic dXNlcjpwYXNz "
        "token=ghp_1234567890abcdef123456 Bearer secretTokenValue12345"
    )
    cleaned = sanitize_error_message(raw)
    assert "superSecret123" not in cleaned
    assert "x-access-token" not in cleaned
    assert "dXNlcjpwYXNz" not in cleaned
    assert "ghp_" not in cleaned
    assert "secretTokenValue12345" not in cleaned
    assert "https://[REDACTED]@github.com/org/repo.git" in cleaned
    assert "https://github.com/org/repo/pull/1" in cleaned
    assert "Basic HTTP 200 mismatch" in cleaned
    assert_no_secrets({"url": "https://github.com/org/repo/pull/1", "note": "Basic HTTP 200 OK"})


def test_assert_no_secrets_allows_github_app_secret_scanning_alerts_permission_only() -> None:
    valid_check_run = {
        "id": 144412245714,
        "name": "Greptile Review",
        "app": {
            "id": 867647,
            "slug": "greptile-apps",
            "permissions": {
                "checks": "write",
                "contents": "write",
                "pull_requests": "write",
                "secret_scanning_alerts": "read",
                "vulnerability_alerts": "read",
            },
        },
    }
    assert_no_secrets(valid_check_run, path="review_observation.raw_payload")
    assert_no_secrets(valid_check_run)

    # Non-permission contexts and non-permission values must still be rejected.
    with pytest.raises(ValidationError):
        assert_no_secrets({"secret_scanning_alerts": "read"})
    with pytest.raises(ValidationError):
        assert_no_secrets(
            {"permissions": {"secret_scanning_alerts": "read"}},
            path="review_observation.raw_payload",
        )
    with pytest.raises(ValidationError):
        assert_no_secrets(
            {"app": {"permissions": {"secret_scanning_alerts": "read"}}},
            path="run.config",
        )
    with pytest.raises(ValidationError):
        assert_no_secrets(
            {"app": {"permissions": {"secret_scanning_alerts": "ghp_1234567890abcdef1234567890"}}},
            path="review_observation.raw_payload",
        )
    with pytest.raises(ValidationError):
        assert_no_secrets(
            {"app": {"permissions": {"secret_scanning_alerts": {"api_key": "value"}}}},
            path="review_observation.raw_payload",
        )
    with pytest.raises(ValidationError):
        assert_no_secrets(
            {
                "app": {
                    "slug": "greptile-apps",
                    "webhook_secret": "real-secret-value",
                    "permissions": {"secret_scanning_alerts": "read"},
                }
            },
            path="review_observation.raw_payload",
        )
    with pytest.raises(ValidationError):
        assert_no_secrets(
            {
                "app": {
                    "permissions": {
                        "secret_scanning_alerts": "read",
                        "client_secret": "read",
                    }
                }
            },
            path="review_observation.raw_payload",
        )
