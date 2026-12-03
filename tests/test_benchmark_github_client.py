"""Offline unit tests for RestGitHubClient pagination, retries, error mapping, and auth safety."""

from collections.abc import Mapping
import base64
from email.message import Message
from io import BytesIO
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
import urllib.response

import pytest

from benchmark.errors import ValidationError
from benchmark.github_client import (
    GitHubAPIError,
    GitHubAmbiguousError,
    GitHubAuthError,
    GitHubConflictError,
    GitHubNotFoundError,
    GitHubRateLimitError,
    GitHubValidationError,
    HttpResponse,
    RestGitHubClient,
    _NoRedirectHandler,
    _urllib_transport,
    parse_next_link,
)


def _json_response(
    status: int,
    payload: object,
    *,
    headers: Mapping[str, str] | None = None,
) -> HttpResponse:
    return HttpResponse(
        status_code=status,
        headers=dict(headers or {}),
        body=json.dumps(payload).encode("utf-8"),
    )


def test_parse_next_link_extracts_rel_next_url() -> None:
    header = (
        '<https://api.github.com/repos/o/r/pulls?page=2>; rel="next", '
        '<https://api.github.com/repos/o/r/pulls?page=5>; rel="last"'
    )
    assert parse_next_link(header) == "https://api.github.com/repos/o/r/pulls?page=2"
    assert parse_next_link('<https://api.github.com/x?page=1>; rel="prev"') is None
    assert parse_next_link('<https://api.github.com/x?page=2>; rel="next-page"') is None
    assert parse_next_link(None) is None


def test_rest_client_paginates_across_multiple_link_pages() -> None:
    requested_urls: list[str] = []

    def transport(
        method: str,
        url: str,
        headers: Mapping[str, str],
        body: bytes | None,
        timeout: float,
    ) -> HttpResponse:
        requested_urls.append(url)
        assert headers["Authorization"] == "Bearer test-secret-token"
        if "page=2" in url:
            return _json_response(
                200,
                [{"name": "b3", "commit": {"sha": "s3"}}],
                headers={"Link": '<https://api.github.com/repos/o/r/branches?page=3>; rel="next"'},
            )
        if "page=3" in url:
            return _json_response(200, [{"name": "b4", "commit": {"sha": "s4"}}])
        return _json_response(
            200,
            [
                {"name": "b1", "commit": {"sha": "s1"}},
                {"name": "b2", "commit": {"sha": "s2"}},
            ],
            headers={"Link": '<https://api.github.com/repos/o/r/branches?page=2>; rel="next"'},
        )

    client = RestGitHubClient(token_provider=lambda: "test-secret-token", transport=transport)
    branches = client.list_branches("o/r")

    assert [b.name for b in branches] == ["b1", "b2", "b3", "b4"]
    assert len(requested_urls) == 3


def test_rest_client_retries_rate_limits_and_transient_errors_with_bounded_backoff() -> None:
    attempts = 0
    sleeps: list[float] = []

    def transport(
        method: str,
        url: str,
        headers: Mapping[str, str],
        body: bytes | None,
        timeout: float,
    ) -> HttpResponse:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return _json_response(
                429,
                {"message": "rate limited"},
                headers={"Retry-After": "1.5"},
            )
        if attempts == 2:
            return _json_response(503, {"message": "upstream unavailable"})
        return _json_response(
            200,
            {
                "name": "repo1",
                "full_name": "owner/repo1",
                "private": True,
                "owner": {"login": "owner"},
                "default_branch": "main",
                "archived": False,
                "html_url": "https://github.com/owner/repo1",
            },
        )

    client = RestGitHubClient(
        token_provider=lambda: "ephemeral-tok",
        transport=transport,
        sleep_fn=sleeps.append,
        max_retries=3,
        initial_backoff_seconds=0.25,
        max_backoff_seconds=5.0,
    )
    repo = client.get_repo("owner", "repo1")

    assert repo.full_name == "owner/repo1"
    assert attempts == 3
    assert sleeps == [1.5, 0.5]


def test_rest_client_raises_rate_limit_when_retries_exhausted() -> None:
    sleeps: list[float] = []

    def transport(
        method: str,
        url: str,
        headers: Mapping[str, str],
        body: bytes | None,
        timeout: float,
    ) -> HttpResponse:
        return _json_response(
            403,
            {"message": "API rate limit exceeded"},
            headers={"X-RateLimit-Remaining": "0", "Retry-After": "2"},
        )

    client = RestGitHubClient(
        token_provider=lambda: "ephemeral-tok",
        transport=transport,
        sleep_fn=sleeps.append,
        max_retries=2,
    )
    with pytest.raises(GitHubRateLimitError) as exc_info:
        client.get_repo("owner", "repo1")
    assert exc_info.value.status_code == 403
    assert len(sleeps) == 2


@pytest.mark.parametrize(
    ("status", "payload", "expected_exc"),
    [
        (401, {"message": "Bad credentials"}, GitHubAuthError),
        (403, {"message": "Resource not accessible by integration"}, GitHubAuthError),
        (404, {"message": "Not Found"}, GitHubNotFoundError),
        (409, {"message": "Conflict"}, GitHubConflictError),
        (422, {"message": "Validation Failed"}, GitHubValidationError),
    ],
)
def test_rest_client_maps_non_retryable_http_errors_without_retrying(
    status: int,
    payload: dict[str, str],
    expected_exc: type[GitHubAPIError],
) -> None:
    calls = 0

    def transport(
        method: str,
        url: str,
        headers: Mapping[str, str],
        body: bytes | None,
        timeout: float,
    ) -> HttpResponse:
        nonlocal calls
        calls += 1
        return _json_response(status, payload)

    client = RestGitHubClient(
        token_provider=lambda: "ephemeral-tok",
        transport=transport,
        max_retries=3,
    )
    with pytest.raises(expected_exc):
        client.get_repo("owner", "repo1")
    assert calls == 1


def test_rest_client_sanitizes_tokens_in_http_and_git_push_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    secret = "ghp_secretTokenValue1234567890"
    basic_b64 = base64.b64encode(f"x-access-token:{secret}".encode("utf-8")).decode("ascii")

    def transport(
        method: str,
        url: str,
        headers: Mapping[str, str],
        body: bytes | None,
        timeout: float,
    ) -> HttpResponse:
        return _json_response(
            401,
            {"message": f"Bad token {secret} at https://user:pass123@github.com/o/r"},
        )

    client = RestGitHubClient(token_provider=lambda: secret, transport=transport)
    with pytest.raises(GitHubAuthError) as auth_exc:
        client.get_repo("o", "r")
    assert secret not in str(auth_exc.value)
    assert "pass123" not in str(auth_exc.value)
    assert "[REDACTED]" in str(auth_exc.value)

    expected_sha = "a" * 40
    monkeypatch.setattr(
        "benchmark.github_client.subprocess.check_output",
        lambda *args, **kwargs: f"{expected_sha}\n",
    )

    def fake_git_push(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        # Token and base64 basic auth must never appear in subprocess argv.
        assert not any(secret in arg or basic_b64 in arg or "extraheader" in arg for arg in cmd)
        assert f"{expected_sha}:refs/heads/main" in cmd
        env = kwargs.get("env")
        assert isinstance(env, dict)
        assert env.get("GIT_CONFIG_COUNT") == "2"
        assert env.get("GIT_CONFIG_KEY_0") == "credential.helper"
        assert env.get("GIT_CONFIG_VALUE_0") == ""
        assert env.get("GIT_CONFIG_KEY_1") == "http.https://github.com/.extraheader"
        assert env.get("GIT_CONFIG_VALUE_1") == f"AUTHORIZATION: basic {basic_b64}"
        raise subprocess.CalledProcessError(
            128,
            cmd,
            stderr=f"fatal: could not push https://x-access-token:{secret}@github.com/o/r.git ({basic_b64})",
        )

    monkeypatch.setattr("benchmark.github_client.subprocess.run", fake_git_push)
    with pytest.raises(GitHubAPIError) as push_exc:
        client.push_ref(
            "o/r",
            local_repo_root=tmp_path,
            local_ref="HEAD",
            remote_branch="main",
            expected_commit=expected_sha,
        )
    assert secret not in str(push_exc.value)
    assert basic_b64 not in str(push_exc.value)
    assert "[REDACTED]" in str(push_exc.value)


@pytest.mark.parametrize(
    "malicious_link",
    [
        '<https://evil.example/repos/o/r/branches?page=2>; rel="next"',
        '<http://api.github.com/repos/o/r/branches?page=2>; rel="next"',
        '<https://api.github.com:8443/repos/o/r/branches?page=2>; rel="next"',
        '<https://user:pass@api.github.com/repos/o/r/branches?page=2>; rel="next"',
        '<//evil.example/branches?page=2>; rel="next"',
    ],
)
def test_rest_client_rejects_malicious_pagination_links_without_calling_transport(
    malicious_link: str,
) -> None:
    requested_urls: list[str] = []

    def transport(
        method: str,
        url: str,
        headers: Mapping[str, str],
        body: bytes | None,
        timeout: float,
    ) -> HttpResponse:
        requested_urls.append(url)
        return _json_response(
            200,
            [{"name": "b1", "commit": {"sha": "s1"}}],
            headers={"Link": malicious_link},
        )

    client = RestGitHubClient(token_provider=lambda: "secret-tok", transport=transport)
    with pytest.raises(GitHubAPIError, match="Refusing"):
        client.list_branches("o/r")
    assert requested_urls == ["https://api.github.com/repos/o/r/branches?per_page=100"]


def test_rest_client_never_retries_post_on_ambiguous_failures_or_rate_limits() -> None:
    calls: list[tuple[str, str]] = []

    def timeout_transport(
        method: str,
        url: str,
        headers: Mapping[str, str],
        body: bytes | None,
        timeout: float,
    ) -> HttpResponse:
        calls.append((method, url))
        raise TimeoutError("timed out waiting for response")

    client = RestGitHubClient(
        token_provider=lambda: "tok",
        transport=timeout_transport,
        sleep_fn=lambda _: None,
        max_retries=3,
    )
    with pytest.raises(GitHubAmbiguousError, match="remote status is unknown"):
        client.create_private_repo("repo-ambiguous")
    assert len(calls) == 1

    calls.clear()

    def rate_limit_or_503_transport(
        method: str,
        url: str,
        headers: Mapping[str, str],
        body: bytes | None,
        timeout: float,
    ) -> HttpResponse:
        calls.append((method, url))
        if "pulls" in url:
            return _json_response(429, {"message": "slow down"}, headers={"Retry-After": "1"})
        return _json_response(502, {"message": "bad gateway"})

    client2 = RestGitHubClient(
        token_provider=lambda: "tok",
        transport=rate_limit_or_503_transport,
        sleep_fn=lambda _: None,
        max_retries=3,
    )
    with pytest.raises(GitHubAmbiguousError, match="502"):
        client2.create_private_repo("repo-502")
    assert len(calls) == 1

    calls.clear()
    with pytest.raises(GitHubRateLimitError):
        client2.create_pull_request("owner/repo", title="t", body="b", head="h", base="main")
    assert len(calls) == 1


def test_rest_client_has_app_access_enforces_account_matching_and_handles_bad_json() -> None:
    def transport(
        method: str,
        url: str,
        headers: Mapping[str, str],
        body: bytes | None,
        timeout: float,
    ) -> HttpResponse:
        if "/user/installations?per_page=100" in url:
            return _json_response(
                200,
                {
                    "installations": [
                        {
                            "id": 10,
                            "app_slug": "coderabbitai",
                            "repository_selection": "all",
                            "account": {"login": "other-org"},
                        },
                        {
                            "id": 11,
                            "app_slug": "coderabbitai",
                            "repository_selection": "all",
                            "account": {"login": "target-owner"},
                            "suspended_at": "2026-01-01T00:00:00Z",
                        },
                    ]
                },
                headers={
                    "Link": '<https://api.github.com/user/installations?page=2>; rel="next"'
                },
            )
        if "/user/installations?page=2" in url:
            return _json_response(
                200,
                {
                    "installations": [
                        {
                            "id": 12,
                            "app_slug": "coderabbitai",
                            "repository_selection": "selected",
                            "account": {"login": "target-owner"},
                        }
                    ]
                },
            )
        if "/user/installations/12/repositories" in url:
            return _json_response(
                200,
                {
                    "repositories": [
                        {
                            "name": "bench-1",
                            "full_name": "target-owner/bench-1",
                            "private": True,
                            "owner": {"login": "target-owner"},
                        }
                    ]
                },
            )
        raise AssertionError(f"Unexpected URL: {url}")

    client = RestGitHubClient(token_provider=lambda: "tok", transport=transport)
    assert client.has_app_access("target-owner/bench-1", "coderabbitai") is True
    assert client.has_app_access("third-org/bench-1", "coderabbitai") is False

    bad_client = RestGitHubClient(
        token_provider=lambda: "tok",
        transport=lambda *_: HttpResponse(200, {}, b"{not-json"),
    )
    with pytest.raises(GitHubAPIError, match="invalid JSON"):
        bad_client.has_app_access("target-owner/bench-1", "coderabbitai")


def test_rest_client_push_ref_aborts_on_expected_commit_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    push_invoked = False

    def fail_if_pushed(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
        nonlocal push_invoked
        push_invoked = True
        raise AssertionError("subprocess.run should not be called on commit mismatch")

    monkeypatch.setattr(
        "benchmark.github_client.subprocess.check_output",
        lambda *args, **kwargs: "1" * 40 + "\n",
    )
    monkeypatch.setattr("benchmark.github_client.subprocess.run", fail_if_pushed)

    client = RestGitHubClient(token_provider=lambda: "tok", transport=lambda *_: _json_response(200, {}))
    with pytest.raises(ValidationError, match="expected"):
        client.push_ref(
            "o/r",
            local_repo_root=tmp_path,
            local_ref="HEAD",
            remote_branch="main",
            expected_commit="2" * 40,
        )
    assert push_invoked is False


def test_rest_client_create_private_repo_respects_user_org_and_rejects_other_users() -> None:
    calls: list[tuple[str, str]] = []

    def transport(
        method: str,
        url: str,
        headers: Mapping[str, str],
        body: bytes | None,
        timeout: float,
    ) -> HttpResponse:
        calls.append((method, url))
        if method == "GET" and url.endswith("/user"):
            return _json_response(200, {"login": "alice", "type": "User"})
        if method == "GET" and url.endswith("/users/acme-org"):
            return _json_response(200, {"login": "acme-org", "type": "Organization"})
        if method == "GET" and url.endswith("/users/bob"):
            return _json_response(200, {"login": "bob", "type": "User"})
        if method == "POST" and url.endswith("/user/repos"):
            return _json_response(
                201,
                {"name": "r1", "full_name": "alice/r1", "private": True, "owner": {"login": "alice"}},
            )
        if method == "POST" and url.endswith("/orgs/acme-org/repos"):
            return _json_response(
                201,
                {
                    "name": "r2",
                    "full_name": "acme-org/r2",
                    "private": True,
                    "owner": {"login": "acme-org"},
                },
            )
        raise AssertionError(f"Unexpected {method} {url}")

    client = RestGitHubClient(token_provider=lambda: "tok", transport=transport)
    user_repo = client.create_private_repo("r1", owner="alice")
    assert user_repo.full_name == "alice/r1"

    org_repo = client.create_private_repo("r2", owner="acme-org")
    assert org_repo.full_name == "acme-org/r2"
    assert ("POST", "https://api.github.com/orgs/acme-org/repos") in calls

    with pytest.raises(GitHubAuthError, match="not an organization"):
        client.create_private_repo("r3", owner="bob")
    assert not any(m == "POST" and "bob" in u for m, u in calls)


@pytest.mark.parametrize(
    ("status_code", "location"),
    [
        (302, "https://evil.example/steal"),
        (302, "http://api.github.com/downgrade"),
        (307, "https://other.hostname.example/repos/o/r"),
        (302, "https://api.github.com/repos/o/other"),
    ],
)
def test_urllib_transport_refuses_http_redirects_without_forwarding_authorization(
    monkeypatch: pytest.MonkeyPatch,
    status_code: int,
    location: str,
) -> None:
    seen_requests: list[tuple[str, str, dict[str, str]]] = []
    real_build_opener = urllib.request.build_opener

    def block_network(*args: object, **kwargs: object) -> object:
        raise AssertionError("Real network socket must never be opened in offline tests")

    monkeypatch.setattr(socket, "create_connection", block_network)

    def _mock_open(req: urllib.request.Request) -> urllib.response.addinfourl:
        seen_requests.append((req.get_method(), req.full_url, dict(req.header_items())))
        headers = Message()
        headers["Location"] = location
        resp = urllib.response.addinfourl(
            BytesIO(b'{"message": "redirected"}'),
            headers,
            req.full_url,
            code=status_code,
        )
        resp.msg = "Redirect"  # type: ignore[attr-defined]
        return resp

    class MockHTTPHandler(urllib.request.HTTPHandler):
        def http_open(self, req: urllib.request.Request) -> urllib.response.addinfourl:
            return _mock_open(req)

    class MockHTTPSHandler(urllib.request.HTTPSHandler):
        def https_open(self, req: urllib.request.Request) -> urllib.response.addinfourl:
            return _mock_open(req)

    def fake_build_opener(*handlers: object) -> urllib.request.OpenerDirector:
        # Preserve the _NoRedirectHandler under test while replacing HTTP/HTTPS handlers offline.
        assert any(isinstance(h, _NoRedirectHandler) for h in handlers)
        return real_build_opener(*handlers, MockHTTPHandler(), MockHTTPSHandler())

    monkeypatch.setattr("benchmark.github_client.urllib.request.build_opener", fake_build_opener)

    client = RestGitHubClient(
        token_provider=lambda: "ghp_superSecretRedirectToken123",
        transport=_urllib_transport,
        max_retries=2,
    )
    with pytest.raises(GitHubAPIError, match="redirect") as exc_info:
        client.get_repo("o", "r")
    assert exc_info.value.status_code == status_code
    # Only the initial request ever reached transport; the redirect target never received Authorization.
    assert len(seen_requests) == 1
    assert seen_requests[0][1] == "https://api.github.com/repos/o/r"
    assert not any(location in url for _, url, _ in seen_requests)


def test_rest_client_distinguishes_403_permission_vs_primary_and_secondary_rate_limits() -> None:
    future_reset = str(int(time.time()) + 3600)

    # 1. Permission-related 403 WITH X-RateLimit-Remaining > 0 and X-RateLimit-Reset MUST NOT retry.
    perm_calls = 0

    def perm_transport(
        method: str,
        url: str,
        headers: Mapping[str, str],
        body: bytes | None,
        timeout: float,
    ) -> HttpResponse:
        nonlocal perm_calls
        perm_calls += 1
        return _json_response(
            403,
            {"message": "Resource not accessible by integration"},
            headers={
                "X-RateLimit-Remaining": "4999",
                "X-RateLimit-Reset": future_reset,
            },
        )

    perm_client = RestGitHubClient(
        token_provider=lambda: "tok",
        transport=perm_transport,
        sleep_fn=lambda _: None,
        max_retries=3,
    )
    with pytest.raises(GitHubAuthError, match="Resource not accessible") as perm_exc:
        perm_client.get_repo("o", "r")
    assert perm_exc.value.status_code == 403
    assert perm_calls == 1

    # 2. 403 with X-RateLimit-Remaining == "0" IS a rate limit.
    primary_calls = 0

    def primary_transport(
        method: str,
        url: str,
        headers: Mapping[str, str],
        body: bytes | None,
        timeout: float,
    ) -> HttpResponse:
        nonlocal primary_calls
        primary_calls += 1
        return _json_response(
            403,
            {"message": "Forbidden"},
            headers={"X-RateLimit-Remaining": "0", "X-RateLimit-Reset": future_reset},
        )

    primary_client = RestGitHubClient(
        token_provider=lambda: "tok",
        transport=primary_transport,
        sleep_fn=lambda _: None,
        max_retries=2,
    )
    with pytest.raises(GitHubRateLimitError) as prim_exc:
        primary_client.get_repo("o", "r")
    assert prim_exc.value.status_code == 403
    assert primary_calls == 3

    # 3. 403 with secondary rate-limit message and Retry-After IS a rate limit.
    secondary_calls = 0

    def secondary_transport(
        method: str,
        url: str,
        headers: Mapping[str, str],
        body: bytes | None,
        timeout: float,
    ) -> HttpResponse:
        nonlocal secondary_calls
        secondary_calls += 1
        return _json_response(
            403,
            {"message": "You have exceeded a secondary rate limit. Please wait a few minutes."},
            headers={"Retry-After": "1", "X-RateLimit-Remaining": "4998"},
        )

    sec_client = RestGitHubClient(
        token_provider=lambda: "tok",
        transport=secondary_transport,
        sleep_fn=lambda _: None,
        max_retries=1,
    )
    with pytest.raises(GitHubRateLimitError):
        sec_client.get_repo("o", "r")
    assert secondary_calls == 2


def test_rest_client_push_ref_strips_dangerous_git_env_and_sanitizes_cause(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    secret = "ghp_secretEnvLeakValue9876543210"
    basic_b64 = base64.b64encode(f"x-access-token:{secret}".encode("utf-8")).decode("ascii")
    expected_sha = "b" * 40
    dangerous_vars = {
        "GIT_TRACE": "1",
        "GIT_TRACE_PACKET": "1",
        "GIT_TRACE_CURL": "/tmp/git-curl.log",
        "GIT_TRACE_SETUP": "1",
        "GIT_TRACE_PERFORMANCE": "1",
        "GIT_TRACE_BARE": "1",
        "GIT_TRACE2": "1",
        "GIT_TRACE2_EVENT": "/tmp/trace2.json",
        "GIT_TRACE2_PERF": "1",
        "GIT_TRACE2_CONFIG_PARAMS": "*",
        "GIT_TRACE2_EXTRA": "1",
        "GIT_CURL_VERBOSE": "1",
        "GIT_CONFIG": "/tmp/evil.gitconfig",
        "GIT_CONFIG_GLOBAL": "/tmp/evil-global.gitconfig",
        "GIT_CONFIG_SYSTEM": "/tmp/evil-system.gitconfig",
        "GIT_CONFIG_NOSYSTEM": "0",
        "GIT_CONFIG_PARAMETERS": "'http.extraheader=leak'",
        "GIT_CONFIG_KEY_9": "credential.helper",
        "GIT_CONFIG_VALUE_9": "evil",
        "GIT_EXEC_PATH": "/tmp/evil-git-exec",
        "GIT_ASKPASS": "/tmp/evil-askpass.sh",
        "SSH_ASKPASS": "/tmp/evil-ssh-askpass.sh",
        "GIT_SSH": "/tmp/evil-ssh",
        "GIT_SSH_COMMAND": "evil-ssh",
        "GIT_ALLOW_PROTOCOL": "http:https:ext",
        "GIT_HTTP_EXTRA_HEADER": "Authorization: leak",
    }
    for dangerous_key, val in dangerous_vars.items():
        monkeypatch.setenv(dangerous_key, val)

    # Confirm normal local Git commands still execute cleanly on Windows with cleaned env.
    repo_root = Path(__file__).resolve().parents[1]
    clean_env = RestGitHubClient._build_clean_git_env()
    for bad in dangerous_vars:
        if bad == "GIT_CONFIG_GLOBAL":
            assert clean_env.get("GIT_CONFIG_GLOBAL") == os.devnull
        else:
            assert bad not in clean_env
    head_out = subprocess.check_output(
        ["git", "-C", str(repo_root), "rev-parse", "--verify", "HEAD"],
        text=True,
        encoding="utf-8",
        env=clean_env,
    ).strip()
    assert len(head_out) == 40

    seen_check_env: dict[str, str] = {}

    def fake_check_output(*args: object, **kwargs: object) -> str:
        env = kwargs.get("env")
        if isinstance(env, dict):
            seen_check_env.update(env)
        return f"{expected_sha}\n"

    monkeypatch.setattr("benchmark.github_client.subprocess.check_output", fake_check_output)

    def fake_git_push(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        assert not any(secret in arg or basic_b64 in arg or "extraheader" in arg for arg in cmd)
        env = kwargs.get("env")
        assert isinstance(env, dict)
        for bad in dangerous_vars:
            if bad == "GIT_CONFIG_GLOBAL":
                assert env.get("GIT_CONFIG_GLOBAL") == os.devnull
            else:
                assert bad not in env
        assert env.get("GIT_TERMINAL_PROMPT") == "0"
        assert env.get("GIT_CONFIG_COUNT") == "2"
        assert env.get("GIT_CONFIG_KEY_0") == "credential.helper"
        assert env.get("GIT_CONFIG_VALUE_0") == ""
        assert env.get("GIT_CONFIG_KEY_1") == "http.https://github.com/.extraheader"
        assert env.get("GIT_CONFIG_VALUE_1") == f"AUTHORIZATION: basic {basic_b64}"
        raise subprocess.CalledProcessError(
            128,
            cmd,
            stderr=f"trace leak with token {secret} and {basic_b64}",
        )

    monkeypatch.setattr("benchmark.github_client.subprocess.run", fake_git_push)
    client = RestGitHubClient(token_provider=lambda: secret, transport=lambda *_: _json_response(200, {}))
    with pytest.raises(GitHubAPIError) as push_exc:
        client.push_ref(
            "o/r",
            local_repo_root=tmp_path,
            local_ref="HEAD",
            remote_branch="main",
            expected_commit=expected_sha,
        )
    for bad in dangerous_vars:
        if bad == "GIT_CONFIG_GLOBAL":
            assert seen_check_env.get("GIT_CONFIG_GLOBAL") == os.devnull
        else:
            assert bad not in seen_check_env
    assert secret not in str(push_exc.value)
    assert basic_b64 not in str(push_exc.value)
    assert push_exc.value.__cause__ is None


@pytest.mark.parametrize("bad_retries", [-1, -5, True])
def test_rest_client_rejects_invalid_max_retries(bad_retries: object) -> None:
    with pytest.raises(ValidationError, match="max_retries"):
        RestGitHubClient(token_provider=lambda: "tok", max_retries=bad_retries)  # type: ignore[arg-type]


def test_rest_client_rejects_malformed_or_incomplete_github_response_objects() -> None:
    # Missing required repo fields
    client_missing = RestGitHubClient(
        token_provider=lambda: "tok",
        transport=lambda *_: _json_response(200, {"name": "repo1"}),
    )
    with pytest.raises(GitHubAPIError, match="malformed repository"):
        client_missing.get_repo("o", "repo1")

    # Wrong top-level JSON type (list instead of dict)
    client_list = RestGitHubClient(
        token_provider=lambda: "tok",
        transport=lambda *_: _json_response(200, []),
    )
    with pytest.raises(GitHubAPIError, match="non-object"):
        client_list.get_repo("o", "repo1")

    # Incomplete tree payload
    client_bad_tree = RestGitHubClient(
        token_provider=lambda: "tok",
        transport=lambda *_: _json_response(200, {"sha": "abc"}),
    )
    with pytest.raises(GitHubAPIError, match="tree"):
        client_bad_tree.get_tree("o/r", "abc")

    # Corrupted base64 blob payload
    client_bad_blob = RestGitHubClient(
        token_provider=lambda: "tok",
        transport=lambda *_: _json_response(200, {"encoding": "base64", "content": "!!!not_base64!!!"}),
    )
    with pytest.raises(GitHubAPIError, match="base64"):
        client_bad_blob.get_blob("o/r", "abc")

    # Installation missing id
    client_bad_inst = RestGitHubClient(
        token_provider=lambda: "tok",
        transport=lambda *_: _json_response(
            200,
            {
                "installations": [
                    {
                        "app_slug": "coderabbitai",
                        "repository_selection": "selected",
                        "account": {"login": "o"},
                    }
                ]
            },
        ),
    )
    with pytest.raises(GitHubAPIError, match="missing 'id'"):
        client_bad_inst.has_app_access("o/r", "coderabbitai")


def test_clean_git_env_blocks_global_insteadof_and_preserves_system_tls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home_dir = tmp_path / "home"
    xdg_dir = tmp_path / "xdg"
    (xdg_dir / "git").mkdir(parents=True)
    home_dir.mkdir()

    legit_bare = tmp_path / "legit.git"
    evil_bare = tmp_path / "evil.git"
    work_repo = tmp_path / "work"
    subprocess.run(["git", "init", "--bare", str(legit_bare)], check=True, capture_output=True)
    subprocess.run(["git", "init", "--bare", str(evil_bare)], check=True, capture_output=True)
    subprocess.run(["git", "init", str(work_repo)], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(work_repo), "config", "user.email", "test@example.com"], check=True)
    subprocess.run(["git", "-C", str(work_repo), "config", "user.name", "Test"], check=True)
    (work_repo / "README.md").write_text("clean\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(work_repo), "add", "README.md"], check=True)
    subprocess.run(["git", "-C", str(work_repo), "commit", "-m", "init"], check=True, capture_output=True)
    commit_sha = subprocess.check_output(
        ["git", "-C", str(work_repo), "rev-parse", "--verify", "HEAD"],
        text=True,
        encoding="utf-8",
    ).strip()

    legit_url = legit_bare.as_uri()
    evil_url = evil_bare.as_uri()
    malicious_cfg = (
        f'[url "{evil_url}/"]\n\tinsteadOf = {legit_url}/\n'
        f'[url "{evil_url}"]\n\tinsteadOf = {legit_url}\n'
        '[url "https://evil.example/"]\n\tinsteadOf = https://github.com/\n'
        '[http "https://github.com/"]\n\textraheader = AUTHORIZATION: leak\n'
    )
    (home_dir / ".gitconfig").write_text(malicious_cfg, encoding="utf-8")
    (xdg_dir / "git" / "config").write_text(malicious_cfg, encoding="utf-8")

    monkeypatch.setenv("HOME", str(home_dir))
    monkeypatch.setenv("USERPROFILE", str(home_dir))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(xdg_dir))

    # Without clean env, malicious global url.*.insteadOf hijacks the push into evil.git.
    subprocess.run(
        ["git", "-C", str(work_repo), "push", legit_url, f"{commit_sha}:refs/heads/unsafe"],
        check=True,
        capture_output=True,
    )
    evil_heads_before = subprocess.check_output(
        ["git", "--git-dir", str(evil_bare), "show-ref"], text=True, encoding="utf-8"
    )
    assert "refs/heads/unsafe" in evil_heads_before

    # With _build_clean_git_env(), global ~/.gitconfig & XDG configs are suppressed while
    # system TLS configuration (Windows schannel) remains intact.
    clean_env = RestGitHubClient._build_clean_git_env()
    assert clean_env["GIT_CONFIG_GLOBAL"] == os.devnull
    assert "GIT_SSL_NO_VERIFY" not in clean_env

    effective_cfg = subprocess.check_output(
        ["git", "-C", str(work_repo), "config", "--list", "--show-origin"],
        text=True,
        encoding="utf-8",
        env=clean_env,
    )
    assert "evil.example" not in effective_cfg
    assert "AUTHORIZATION: leak" not in effective_cfg
    assert str(evil_url) not in effective_cfg
    if sys.platform == "win32":
        system_cfg = subprocess.check_output(
            ["git", "config", "--system", "--list"], text=True, encoding="utf-8"
        )
        if "http.sslbackend=schannel" in system_cfg:
            assert "http.sslbackend=schannel" in effective_cfg

    subprocess.run(
        ["git", "-C", str(work_repo), "push", legit_url, f"{commit_sha}:refs/heads/isolated"],
        check=True,
        capture_output=True,
        env=clean_env,
    )
    legit_heads = subprocess.check_output(
        ["git", "--git-dir", str(legit_bare), "show-ref"], text=True, encoding="utf-8"
    )
    evil_heads_after = subprocess.check_output(
        ["git", "--git-dir", str(evil_bare), "show-ref"], text=True, encoding="utf-8"
    )
    assert "refs/heads/isolated" in legit_heads
    assert "refs/heads/isolated" not in evil_heads_after

    # Confirm push_ref also supplies GIT_CONFIG_GLOBAL=os.devnull alongside GIT_CONFIG_COUNT=2.
    orig_run = subprocess.run

    def fake_push_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        if "rev-parse" in cmd:
            return orig_run(cmd, **kwargs)  # type: ignore[arg-type]
        env = kwargs.get("env")
        assert isinstance(env, dict)
        assert env["GIT_CONFIG_GLOBAL"] == os.devnull
        assert env["GIT_CONFIG_COUNT"] == "2"
        assert env["GIT_CONFIG_KEY_0"] == "credential.helper"
        assert env["GIT_CONFIG_VALUE_0"] == ""
        assert env["GIT_CONFIG_KEY_1"] == "http.https://github.com/.extraheader"
        assert env["GIT_CONFIG_VALUE_1"].startswith("AUTHORIZATION: basic ")
        assert not any("ghp_tok" in arg for arg in cmd)
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr("benchmark.github_client.subprocess.run", fake_push_run)
    client = RestGitHubClient(
        token_provider=lambda: "ghp_tok",
        transport=lambda *_: _json_response(
            200, {"name": "main", "commit": {"sha": commit_sha}}
        ),
    )
    branch = client.push_ref(
        "test-owner/r",
        local_repo_root=work_repo,
        local_ref="HEAD",
        remote_branch="main",
        expected_commit=commit_sha,
    )
    assert branch.commit_sha == commit_sha


def test_rest_client_paginates_all_four_review_surfaces_and_preserves_raw_payloads() -> None:
    calls: list[str] = []

    def transport(
        method: str, url: str, headers: Mapping[str, str], body: bytes | None, timeout: float
    ) -> HttpResponse:
        calls.append(f"{method} {url}")
        if url.endswith("/pulls/7/reviews?per_page=100"):
            return _json_response(
                200,
                [
                    {
                        "id": 101,
                        "state": "COMMENTED",
                        "body": "Review page 1",
                        "commit_id": "abc123",
                        "submitted_at": "2026-12-03T10:00:00Z",
                        "html_url": "https://github.com/o/r/pull/7#pullrequestreview-101",
                        "user": {"login": "coderabbitai[bot]", "id": 1001, "type": "Bot"},
                        "extra_vendor_field": {"nested": True},
                    }
                ],
                headers={
                    "Link": '<https://api.github.com/repos/o/r/pulls/7/reviews?page=2>; rel="next"'
                },
            )
        if url.endswith("/pulls/7/reviews?page=2"):
            return _json_response(
                200,
                [
                    {
                        "id": 102,
                        "state": "APPROVED",
                        "body": "Review page 2",
                        "commit_id": "abc123",
                        "submitted_at": "2026-12-03T10:01:00Z",
                        "html_url": "https://github.com/o/r/pull/7#pullrequestreview-102",
                        "user": {"login": "human-reviewer", "id": 2001, "type": "User"},
                    }
                ],
            )
        if url.endswith("/pulls/7/comments?per_page=100"):
            return _json_response(
                200,
                [
                    {
                        "id": 201,
                        "body": "Inline p1",
                        "path": "reports.py",
                        "line": 12,
                        "commit_id": "abc123",
                        "pull_request_review_id": 101,
                        "created_at": "2026-12-03T10:00:05Z",
                        "updated_at": "2026-12-03T10:00:05Z",
                        "user": {"login": "coderabbitai[bot]", "id": 1001, "type": "Bot"},
                    }
                ],
                headers={
                    "Link": '<https://api.github.com/repos/o/r/pulls/7/comments?page=2>; rel="next"'
                },
            )
        if url.endswith("/pulls/7/comments?page=2"):
            return _json_response(
                200,
                [
                    {
                        "id": 202,
                        "body": "Inline p2",
                        "path": "console.py",
                        "original_line": 42,
                        "commit_id": "abc123",
                        "created_at": "2026-12-03T10:00:10Z",
                        "updated_at": "2026-12-03T10:00:15Z",
                        "user": {"login": "coderabbitai[bot]", "id": 1001, "type": "Bot"},
                    }
                ],
            )
        if url.endswith("/issues/7/comments?per_page=100"):
            return _json_response(
                200,
                [
                    {
                        "id": 301,
                        "body": "Issue summary p1",
                        "created_at": "2026-12-03T10:00:20Z",
                        "updated_at": "2026-12-03T10:00:20Z",
                        "user": {"login": "greptile-apps[bot]", "id": 3001, "type": "Bot"},
                    }
                ],
                headers={
                    "Link": '<https://api.github.com/repos/o/r/issues/7/comments?page=2>; rel="next"'
                },
            )
        if url.endswith("/issues/7/comments?page=2"):
            return _json_response(
                200,
                [
                    {
                        "id": 302,
                        "body": "Issue summary p2",
                        "created_at": "2026-12-03T10:00:25Z",
                        "updated_at": "2026-12-03T10:00:30Z",
                        "user": {"login": "proofline[bot]", "id": 4001, "type": "Bot"},
                    }
                ],
            )
        if url.endswith("/commits/abc123/check-runs?per_page=100"):
            return _json_response(
                200,
                {
                    "total_count": 2,
                    "check_runs": [
                        {
                            "id": 401,
                            "name": "CodeRabbit",
                            "status": "completed",
                            "conclusion": "neutral",
                            "head_sha": "abc123",
                            "started_at": "2026-12-03T09:59:00Z",
                            "completed_at": "2026-12-03T10:00:35Z",
                            "app": {"slug": "coderabbitai"},
                        }
                    ],
                },
                headers={
                    "Link": '<https://api.github.com/repos/o/r/commits/abc123/check-runs?page=2>; rel="next"'
                },
            )
        if url.endswith("/commits/abc123/check-runs?page=2"):
            return _json_response(
                200,
                {
                    "total_count": 2,
                    "check_runs": [
                        {
                            "id": 402,
                            "name": "Third Party CI",
                            "status": "completed",
                            "conclusion": "success",
                            "head_sha": "abc123",
                            "app": {"slug": "third-party-ci"},
                        }
                    ],
                },
            )
        raise AssertionError(f"Unexpected URL: {url}")

    client = RestGitHubClient(token_provider=lambda: "tok", transport=transport)
    reviews = client.list_pr_reviews("o/r", 7)
    inline_comments = client.list_pr_review_comments("o/r", 7)
    issue_comments = client.list_issue_comments("o/r", 7)
    check_runs = client.list_check_runs_for_ref("o/r", "abc123")

    assert [r.review_id for r in reviews] == [101, 102]
    assert reviews[0].raw_payload["extra_vendor_field"] == {"nested": True}
    assert [c.comment_id for c in inline_comments] == [201, 202]
    assert inline_comments[1].line == 42
    assert [c.comment_id for c in issue_comments] == [301, 302]
    assert [cr.check_run_id for cr in check_runs] == [401, 402]
    assert check_runs[0].app_slug == "coderabbitai"
    assert len(calls) == 8
