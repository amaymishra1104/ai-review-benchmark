"""GitHub client abstraction, paginated REST implementation, and offline FakeGitHubClient."""

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
import base64
import binascii
import copy
from email.message import Message
import json
import os
from pathlib import Path
import re
import subprocess
import threading
import time
from typing import Any, Protocol, runtime_checkable
import urllib.error
import urllib.parse
import urllib.request

from benchmark.errors import BenchmarkError, ValidationError
from benchmark.fingerprint import sanitize_error_message


class GitHubAPIError(BenchmarkError):
    """Base error for GitHub REST or Git transport failures."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        retryable: bool = False,
        retry_after_seconds: float | None = None,
    ) -> None:
        self.status_code = status_code
        self.retryable = retryable
        self.retry_after_seconds = retry_after_seconds
        super().__init__(sanitize_error_message(message))


class GitHubAuthError(GitHubAPIError):
    """Raised on HTTP 401/403 authentication or authorization failures."""


class GitHubRateLimitError(GitHubAPIError):
    """Raised when primary or secondary GitHub API rate limits are hit."""


class GitHubNotFoundError(GitHubAPIError):
    """Raised on HTTP 404 or missing repository/ref/PR resources."""


class GitHubConflictError(GitHubAPIError):
    """Raised on HTTP 409 conflicts such as non-fast-forward or state mismatch."""


class GitHubValidationError(GitHubAPIError):
    """Raised on HTTP 422 validation errors from GitHub."""


class GitHubAmbiguousError(GitHubAPIError):
    """Raised when a non-idempotent POST fails ambiguously and remote status is unknown."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
    ) -> None:
        super().__init__(message, status_code=status_code, retryable=False)


@dataclass(frozen=True)
class GitHubRepo:
    owner: str
    name: str
    full_name: str
    private: bool
    default_branch: str
    archived: bool
    html_url: str


@dataclass(frozen=True)
class GitTreeEntry:
    path: str
    mode: str
    entry_type: str
    sha: str
    size: int | None = None


@dataclass(frozen=True)
class GitTree:
    sha: str
    truncated: bool
    entries: tuple[GitTreeEntry, ...]


@dataclass(frozen=True)
class GitCommit:
    sha: str
    tree_sha: str
    message: str


@dataclass(frozen=True)
class GitBranch:
    name: str
    commit_sha: str


@dataclass(frozen=True)
class GitHubPullRequest:
    number: int
    html_url: str
    state: str
    title: str
    body: str
    base_ref: str
    head_ref: str
    head_sha: str
    draft: bool = False
    merged: bool = False


@dataclass(frozen=True)
class GitHubCompareResult:
    base_commit: str
    head_commit: str
    changed_files: tuple[str, ...]
    status: str


@dataclass(frozen=True)
class GitHubPullRequestReview:
    review_id: int
    state: str
    body: str
    user_login: str | None
    user_id: int | None
    user_type: str | None
    commit_id: str | None
    submitted_at: str | None
    html_url: str
    raw_payload: dict[str, Any]


@dataclass(frozen=True)
class GitHubReviewComment:
    comment_id: int
    body: str
    user_login: str | None
    user_id: int | None
    user_type: str | None
    path: str | None
    line: int | None
    commit_id: str | None
    pull_request_review_id: int | None
    in_reply_to_id: int | None
    created_at: str | None
    updated_at: str | None
    html_url: str
    raw_payload: dict[str, Any]


@dataclass(frozen=True)
class GitHubIssueComment:
    comment_id: int
    body: str
    user_login: str | None
    user_id: int | None
    user_type: str | None
    created_at: str | None
    updated_at: str | None
    html_url: str
    raw_payload: dict[str, Any]


@dataclass(frozen=True)
class GitHubCheckRun:
    check_run_id: int
    name: str
    status: str
    conclusion: str | None
    head_sha: str
    app_slug: str | None
    started_at: str | None
    completed_at: str | None
    html_url: str
    raw_payload: dict[str, Any]


@dataclass(frozen=True)
class HttpResponse:
    status_code: int
    headers: Mapping[str, str]
    body: bytes


HttpTransport = Callable[[str, str, Mapping[str, str], bytes | None, float], HttpResponse]
TokenProvider = Callable[[], str]
SleepFn = Callable[[float], None]

_LINK_ENTRY_RE = re.compile(r"<([^>]+)>\s*([^<]*)")
_REL_PARAM_RE = re.compile(r';\s*rel\s*=\s*(?:"([^"]*)"|\'([^\']*)\'|([^\s;,]+))', re.IGNORECASE)
_IDEMPOTENT_HTTP_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})


def parse_next_link(link_header: str | None) -> str | None:
    """Extract the exact `rel="next"` URL from a GitHub HTTP Link header."""
    if not link_header:
        return None
    for match in _LINK_ENTRY_RE.finditer(link_header):
        url_candidate = match.group(1).strip()
        params_part = match.group(2)
        for rel_match in _REL_PARAM_RE.finditer(params_part):
            rel_value = rel_match.group(1) or rel_match.group(2) or rel_match.group(3) or ""
            rel_tokens = {tok.lower() for tok in rel_value.split() if tok}
            if "next" in rel_tokens:
                return url_candidate
    return None


def default_token_provider() -> str:
    """Resolve an ephemeral GitHub token from environment variables without persisting it."""
    for env_name in ("GITHUB_TOKEN", "GH_TOKEN"):
        token = os.environ.get(env_name, "").strip()
        if token:
            return token
    raise GitHubAuthError(
        "Missing GitHub token; set GITHUB_TOKEN or GH_TOKEN in the environment.",
        status_code=401,
    )


def _header_lookup(headers: Mapping[str, str], name: str) -> str | None:
    target = name.lower()
    for key, value in headers.items():
        if key.lower() == target:
            return value
    return None


_DANGEROUS_GIT_ENV_VARS = frozenset(
    {
        "GIT_TRACE",
        "GIT_TRACE_PACKET",
        "GIT_TRACE_CURL",
        "GIT_TRACE_SETUP",
        "GIT_TRACE_PERFORMANCE",
        "GIT_TRACE_BARE",
        "GIT_TRACE2",
        "GIT_TRACE2_EVENT",
        "GIT_TRACE2_PERF",
        "GIT_TRACE2_CONFIG_PARAMS",
        "GIT_CURL_VERBOSE",
        "GIT_CONFIG",
        "GIT_CONFIG_GLOBAL",
        "GIT_CONFIG_SYSTEM",
        "GIT_CONFIG_NOSYSTEM",
        "GIT_CONFIG_PARAMETERS",
        "GIT_CONFIG_COUNT",
        "GIT_EXEC_PATH",
        "GIT_TEMPLATE_DIR",
        "GIT_ASKPASS",
        "SSH_ASKPASS",
        "GIT_SSH",
        "GIT_SSH_COMMAND",
        "GIT_CREDENTIAL_HELPER",
        "GIT_ALLOW_PROTOCOL",
        "GIT_HTTP_EXTRA_HEADER",
        "GIT_HTTP_USER_AGENT",
        "GIT_HTTP_PROXY_AUTHMETHOD",
        "GIT_SSL_NO_VERIFY",
        "GIT_EXTERNAL_DIFF",
        "GIT_OBJECT_DIRECTORY",
        "GIT_ALTERNATE_OBJECT_DIRECTORIES",
    }
)


def _parse_retry_after(
    headers: Mapping[str, str],
    *,
    include_rate_limit_reset: bool = False,
) -> float | None:
    retry_after = _header_lookup(headers, "Retry-After")
    if retry_after:
        try:
            return max(0.0, float(retry_after))
        except ValueError:
            pass
    if include_rate_limit_reset:
        reset = _header_lookup(headers, "X-RateLimit-Reset")
        if reset:
            try:
                delay = float(reset) - time.time()
                return max(0.0, delay)
            except ValueError:
                pass
    return None


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Disable automatic HTTP 3xx redirects so Authorization headers can never be forwarded."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Message,
        newurl: str,
    ) -> None:
        return None


def _urllib_transport(
    method: str,
    url: str,
    headers: Mapping[str, str],
    body: bytes | None,
    timeout: float,
) -> HttpResponse:
    req = urllib.request.Request(url, data=body, headers=dict(headers), method=method)
    opener = urllib.request.build_opener(_NoRedirectHandler())
    try:
        with opener.open(req, timeout=timeout) as resp:
            resp_headers = {k: v for k, v in resp.headers.items()}
            return HttpResponse(resp.status, resp_headers, resp.read())
    except urllib.error.HTTPError as err:
        try:
            resp_headers = {k: v for k, v in err.headers.items()} if err.headers else {}
            return HttpResponse(err.code, resp_headers, err.read())
        finally:
            err.close()


@runtime_checkable
class GitHubClient(Protocol):
    """Protocol abstracting GitHub repository, Git object, branch, and PR operations."""

    def get_repo(self, owner: str, repo_name: str) -> GitHubRepo: ...

    def create_private_repo(
        self, name: str, *, owner: str | None = None, description: str = ""
    ) -> GitHubRepo: ...

    def archive_repo(self, owner: str, repo_name: str) -> GitHubRepo: ...

    def delete_repo(self, owner: str, repo_name: str) -> None: ...

    def get_branch(self, full_name: str, branch: str) -> GitBranch: ...

    def list_branches(self, full_name: str) -> list[GitBranch]: ...

    def get_commit(self, full_name: str, commit_sha: str) -> GitCommit: ...

    def get_tree(self, full_name: str, tree_sha: str, *, recursive: bool = True) -> GitTree: ...

    def get_blob(self, full_name: str, blob_sha: str) -> bytes: ...

    def compare_commits(
        self, full_name: str, base_commit: str, head_commit: str
    ) -> GitHubCompareResult: ...

    def push_ref(
        self,
        full_name: str,
        *,
        local_repo_root: Path,
        local_ref: str,
        remote_branch: str,
        expected_commit: str,
    ) -> GitBranch: ...

    def has_app_access(self, full_name: str, app_slug: str) -> bool: ...

    def find_pr_by_head(self, full_name: str, head_branch: str) -> GitHubPullRequest | None: ...

    def list_pull_requests(
        self, full_name: str, *, state: str = "all"
    ) -> list[GitHubPullRequest]: ...

    def create_pull_request(
        self,
        full_name: str,
        *,
        title: str,
        body: str,
        head: str,
        base: str = "main",
        draft: bool = False,
    ) -> GitHubPullRequest: ...

    def close_pull_request(self, full_name: str, pr_number: int) -> GitHubPullRequest: ...

    def list_pr_reviews(self, full_name: str, pr_number: int) -> list[GitHubPullRequestReview]: ...

    def list_pr_review_comments(
        self, full_name: str, pr_number: int
    ) -> list[GitHubReviewComment]: ...

    def list_issue_comments(self, full_name: str, pr_number: int) -> list[GitHubIssueComment]: ...

    def list_check_runs_for_ref(self, full_name: str, ref: str) -> list[GitHubCheckRun]: ...


class RestGitHubClient:
    """GitHub REST v3 client with Link-header pagination, retry/backoff, and ephemeral auth."""

    def __init__(
        self,
        *,
        token_provider: TokenProvider | None = None,
        api_base_url: str = "https://api.github.com",
        transport: HttpTransport | None = None,
        sleep_fn: SleepFn | None = None,
        max_retries: int = 3,
        initial_backoff_seconds: float = 0.5,
        max_backoff_seconds: float = 8.0,
        timeout_seconds: float = 15.0,
    ) -> None:
        self._token_provider = token_provider or default_token_provider
        cleaned_base = api_base_url.rstrip("/")
        parsed_base = urllib.parse.urlsplit(cleaned_base)
        if (
            parsed_base.scheme.lower() != "https"
            or not parsed_base.hostname
            or parsed_base.username is not None
            or parsed_base.password is not None
        ):
            raise ValidationError(
                f"GitHub api_base_url must be a clean HTTPS URL without credentials, got {api_base_url!r}."
            )
        self._api_base_url = cleaned_base
        self._expected_origin = (
            parsed_base.scheme.lower(),
            parsed_base.hostname.lower(),
            parsed_base.port or 443,
        )
        if isinstance(max_retries, bool) or not isinstance(max_retries, int) or max_retries < 0:
            raise ValidationError(
                f"max_retries must be a non-negative integer, got {max_retries!r}."
            )
        self._transport = transport or _urllib_transport
        self._sleep = sleep_fn or time.sleep
        self._max_retries = max_retries
        self._initial_backoff = initial_backoff_seconds
        self._max_backoff = max_backoff_seconds
        self._timeout = timeout_seconds

    def _resolve_safe_url(self, path_or_url: str) -> str:
        """Validate relative API paths or full pagination URLs before attaching credentials."""
        if not isinstance(path_or_url, str) or not path_or_url.strip():
            raise GitHubAPIError("Empty GitHub request URL.")
        candidate = path_or_url.strip()
        if candidate.startswith("/") and not candidate.startswith("//"):
            return f"{self._api_base_url}{candidate}"

        parsed = urllib.parse.urlsplit(candidate)
        if parsed.scheme.lower() != "https":
            raise GitHubAPIError(
                f"Refusing non-HTTPS GitHub URL ({parsed.scheme!r}) for security."
            )
        if parsed.username is not None or parsed.password is not None:
            raise GitHubAPIError("Refusing GitHub URL containing embedded credentials.")
        if not parsed.hostname:
            raise GitHubAPIError("Refusing malformed GitHub URL without a hostname.")
        origin = (
            parsed.scheme.lower(),
            parsed.hostname.lower(),
            parsed.port or 443,
        )
        if origin != self._expected_origin:
            raise GitHubAPIError(
                f"Refusing cross-origin GitHub URL host={parsed.hostname!r} port={parsed.port or 443}."
            )
        return candidate

    @staticmethod
    def _sanitize_with_secrets(message: str, *secrets: str) -> str:
        cleaned = sanitize_error_message(message)
        for secret in secrets:
            if secret:
                cleaned = cleaned.replace(secret, "[REDACTED]")
        return cleaned

    def _build_headers(self) -> dict[str, str]:
        token = self._token_provider()
        if not token:
            raise GitHubAuthError("GitHub token provider returned an empty token.", status_code=401)
        return {
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {token}",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "ai-review-benchmarks/phase3a",
            "Content-Type": "application/json",
        }

    def _raise_for_status(self, response: HttpResponse, url: str) -> None:
        status = response.status_code
        raw_text = response.body.decode("utf-8", errors="replace")
        detail = raw_text
        try:
            parsed = json.loads(raw_text) if raw_text.strip() else {}
            if isinstance(parsed, dict) and parsed.get("message"):
                detail = str(parsed["message"])
        except json.JSONDecodeError:
            pass
        safe_detail = sanitize_error_message(detail)
        safe_url = urllib.parse.urlsplit(url).path

        if 300 <= status < 400:
            location = sanitize_error_message(_header_lookup(response.headers, "Location") or "")
            raise GitHubAPIError(
                f"GitHub HTTP redirect ({status}) refused at {safe_url}"
                + (f" -> {location}" if location else ""),
                status_code=status,
                retryable=False,
            )
        if status == 401:
            raise GitHubAuthError(
                f"GitHub authentication failed (401) at {safe_url}: {safe_detail}",
                status_code=401,
            )
        if status == 403:
            remaining = (_header_lookup(response.headers, "X-RateLimit-Remaining") or "").strip()
            explicit_retry_after = _parse_retry_after(
                response.headers, include_rate_limit_reset=False
            )
            lower_detail = safe_detail.lower()
            is_rate_limit = (
                remaining == "0"
                or explicit_retry_after is not None
                or "rate limit" in lower_detail
                or "abuse detection" in lower_detail
            )
            if is_rate_limit:
                retry_delay = _parse_retry_after(
                    response.headers, include_rate_limit_reset=True
                )
                raise GitHubRateLimitError(
                    f"GitHub rate limit (403) at {safe_url}: {safe_detail}",
                    status_code=403,
                    retryable=True,
                    retry_after_seconds=retry_delay,
                )
            raise GitHubAuthError(
                f"GitHub forbidden (403) at {safe_url}: {safe_detail}",
                status_code=403,
            )
        if status == 404:
            raise GitHubNotFoundError(
                f"GitHub resource not found (404) at {safe_url}: {safe_detail}",
                status_code=404,
            )
        if status == 409:
            raise GitHubConflictError(
                f"GitHub conflict (409) at {safe_url}: {safe_detail}",
                status_code=409,
            )
        if status == 422:
            raise GitHubValidationError(
                f"GitHub validation failed (422) at {safe_url}: {safe_detail}",
                status_code=422,
            )
        if status == 429:
            raise GitHubRateLimitError(
                f"GitHub rate limit exceeded (429) at {safe_url}: {safe_detail}",
                status_code=429,
                retryable=True,
                retry_after_seconds=_parse_retry_after(
                    response.headers, include_rate_limit_reset=True
                ),
            )
        if status >= 500:
            raise GitHubAPIError(
                f"GitHub server error ({status}) at {safe_url}: {safe_detail}",
                status_code=status,
                retryable=True,
            )
        raise GitHubAPIError(
            f"GitHub unexpected status ({status}) at {safe_url}: {safe_detail}",
            status_code=status,
        )

    def _request_raw(
        self,
        method: str,
        path_or_url: str,
        *,
        payload: Mapping[str, Any] | None = None,
    ) -> HttpResponse:
        url = self._resolve_safe_url(path_or_url)
        normalized_method = method.upper()
        is_post = normalized_method == "POST"
        allow_retry = normalized_method in _IDEMPOTENT_HTTP_METHODS
        body_bytes = json.dumps(payload).encode("utf-8") if payload is not None else None
        safe_url = urllib.parse.urlsplit(url).path

        for attempt in range(self._max_retries + 1):
            headers = self._build_headers()
            try:
                response = self._transport(normalized_method, url, headers, body_bytes, self._timeout)
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                if is_post:
                    raise GitHubAmbiguousError(
                        f"Ambiguous POST transport failure at {safe_url}; "
                        f"remote status is unknown and request was not retried: "
                        f"{sanitize_error_message(str(exc))}"
                    ) from exc
                if not allow_retry or attempt >= self._max_retries:
                    raise GitHubAPIError(
                        f"GitHub transport error after {attempt + 1} attempts: {exc}",
                        retryable=allow_retry,
                    ) from exc
                delay = min(self._max_backoff, self._initial_backoff * (2**attempt))
                self._sleep(delay)
                continue

            if 200 <= response.status_code < 300:
                return response

            try:
                self._raise_for_status(response, url)
            except GitHubAPIError as api_err:
                if is_post and api_err.status_code is not None and api_err.status_code >= 500:
                    raise GitHubAmbiguousError(
                        f"Ambiguous POST server error ({api_err.status_code}) at {safe_url}; "
                        f"remote status is unknown and request was not retried: {api_err}",
                        status_code=api_err.status_code,
                    ) from api_err
                if not allow_retry or not api_err.retryable or attempt >= self._max_retries:
                    raise
                delay = (
                    min(self._max_backoff, api_err.retry_after_seconds)
                    if api_err.retry_after_seconds is not None
                    else min(self._max_backoff, self._initial_backoff * (2**attempt))
                )
                self._sleep(delay)

        raise AssertionError("Unreachable retry loop termination")  # pragma: no cover

    def _request_json(
        self,
        method: str,
        path_or_url: str,
        *,
        payload: Mapping[str, Any] | None = None,
    ) -> Any:
        response = self._request_raw(method, path_or_url, payload=payload)
        if not response.body.strip():
            return None
        try:
            return json.loads(response.body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise GitHubAPIError(f"GitHub returned invalid JSON payload: {exc}") from exc

    def _request_paginated(self, path: str) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        next_url: str | None = path
        while next_url is not None:
            response = self._request_raw("GET", next_url)
            try:
                page = json.loads(response.body.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise GitHubAPIError(f"GitHub returned invalid JSON page: {exc}") from exc
            if not isinstance(page, list):
                raise GitHubAPIError(
                    f"Expected JSON list for paginated endpoint {next_url!r}, got {type(page).__name__}."
                )
            items.extend(page)
            link_header = _header_lookup(response.headers, "Link")
            next_url = parse_next_link(link_header)
        return items

    @staticmethod
    def _require_mapping(data: Any, context: str) -> Mapping[str, Any]:
        if not isinstance(data, Mapping):
            raise GitHubAPIError(
                f"GitHub returned incomplete or non-object payload for {context}: "
                f"expected mapping, got {type(data).__name__}."
            )
        return data

    @classmethod
    def _to_repo(cls, data: Any) -> GitHubRepo:
        obj = cls._require_mapping(data, "repository")
        try:
            owner_data = obj.get("owner") or {}
            owner_login = owner_data.get("login") if isinstance(owner_data, Mapping) else None
            full_name = obj["full_name"]
            name = obj["name"]
            private = obj["private"]
            if not isinstance(full_name, str) or not isinstance(name, str) or not isinstance(private, bool):
                raise TypeError("invalid repository field types")
            owner = str(owner_login or full_name.split("/", 1)[0])
            return GitHubRepo(
                owner=owner,
                name=name,
                full_name=full_name,
                private=private,
                default_branch=str(obj.get("default_branch") or "main"),
                archived=bool(obj.get("archived", False)),
                html_url=str(obj.get("html_url", "")),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise GitHubAPIError(f"GitHub returned malformed repository object: {exc}") from None

    @classmethod
    def _to_pr(cls, data: Any) -> GitHubPullRequest:
        obj = cls._require_mapping(data, "pull request")
        try:
            base_obj = cls._require_mapping(obj["base"], "pull request base")
            head_obj = cls._require_mapping(obj["head"], "pull request head")
            return GitHubPullRequest(
                number=int(obj["number"]),
                html_url=str(obj["html_url"]),
                state=str(obj["state"]),
                title=str(obj["title"]),
                body=str(obj.get("body") or ""),
                base_ref=str(base_obj["ref"]),
                head_ref=str(head_obj["ref"]),
                head_sha=str(head_obj["sha"]),
                draft=bool(obj.get("draft", False)),
                merged=bool(obj.get("merged", False)),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise GitHubAPIError(f"GitHub returned malformed pull request object: {exc}") from None

    def get_repo(self, owner: str, repo_name: str) -> GitHubRepo:
        data = self._request_json("GET", f"/repos/{owner}/{repo_name}")
        return self._to_repo(data)

    def create_private_repo(
        self, name: str, *, owner: str | None = None, description: str = ""
    ) -> GitHubRepo:
        payload = {"name": name, "description": description, "private": True, "auto_init": False}
        if owner is None:
            data = self._request_json("POST", "/user/repos", payload=payload)
            return self._to_repo(data)

        requested_owner = owner.strip()
        if not requested_owner:
            raise ValidationError("Repository owner must be a non-empty string.")
        auth_user = self._require_mapping(self._request_json("GET", "/user"), "/user")
        auth_login = str(auth_user.get("login") or "")
        if auth_login and requested_owner.lower() == auth_login.lower():
            data = self._request_json("POST", "/user/repos", payload=payload)
        else:
            encoded_owner = urllib.parse.quote(requested_owner, safe="")
            owner_profile = self._require_mapping(
                self._request_json("GET", f"/users/{encoded_owner}"), f"/users/{requested_owner}"
            )
            owner_type = str(owner_profile.get("type") or "")
            if owner_type != "Organization":
                raise GitHubAuthError(
                    f"Cannot create private repository under owner {requested_owner!r}: "
                    f"authenticated user is {auth_login!r} and {requested_owner!r} is not an organization.",
                    status_code=403,
                )
            data = self._request_json(
                "POST", f"/orgs/{encoded_owner}/repos", payload=payload
            )

        repo = self._to_repo(data)
        if (
            repo.owner.lower() != requested_owner.lower()
            or repo.full_name.lower() != f"{requested_owner}/{name}".lower()
        ):
            raise GitHubAPIError(
                f"Created repository {repo.full_name!r} does not match requested {requested_owner}/{name!s}."
            )
        return repo

    def archive_repo(self, owner: str, repo_name: str) -> GitHubRepo:
        data = self._request_json("PATCH", f"/repos/{owner}/{repo_name}", payload={"archived": True})
        return self._to_repo(data)

    def delete_repo(self, owner: str, repo_name: str) -> None:
        self._request_raw("DELETE", f"/repos/{owner}/{repo_name}")

    def get_branch(self, full_name: str, branch: str) -> GitBranch:
        encoded = urllib.parse.quote(branch, safe="")
        data = self._require_mapping(
            self._request_json("GET", f"/repos/{full_name}/branches/{encoded}"), "branch"
        )
        try:
            commit_obj = self._require_mapping(data["commit"], "branch.commit")
            return GitBranch(name=str(data["name"]), commit_sha=str(commit_obj["sha"]))
        except (KeyError, TypeError) as exc:
            raise GitHubAPIError(f"GitHub returned malformed branch object: {exc}") from None

    def list_branches(self, full_name: str) -> list[GitBranch]:
        pages = self._request_paginated(f"/repos/{full_name}/branches?per_page=100")
        branches: list[GitBranch] = []
        for item in pages:
            obj = self._require_mapping(item, "branch list item")
            try:
                commit_obj = self._require_mapping(obj["commit"], "branch.commit")
                branches.append(GitBranch(name=str(obj["name"]), commit_sha=str(commit_obj["sha"])))
            except (KeyError, TypeError) as exc:
                raise GitHubAPIError(f"GitHub returned malformed branch entry: {exc}") from None
        return branches

    def get_commit(self, full_name: str, commit_sha: str) -> GitCommit:
        data = self._require_mapping(
            self._request_json("GET", f"/repos/{full_name}/git/commits/{commit_sha}"), "commit"
        )
        try:
            tree_obj = self._require_mapping(data["tree"], "commit.tree")
            return GitCommit(
                sha=str(data["sha"]),
                tree_sha=str(tree_obj["sha"]),
                message=str(data.get("message") or ""),
            )
        except (KeyError, TypeError) as exc:
            raise GitHubAPIError(f"GitHub returned malformed commit object: {exc}") from None

    def get_tree(self, full_name: str, tree_sha: str, *, recursive: bool = True) -> GitTree:
        suffix = "?recursive=1" if recursive else ""
        data = self._require_mapping(
            self._request_json("GET", f"/repos/{full_name}/git/trees/{tree_sha}{suffix}"), "tree"
        )
        raw_entries = data.get("tree")
        if not isinstance(raw_entries, list):
            raise GitHubAPIError("GitHub returned incomplete tree payload missing 'tree' list.")
        parsed_entries: list[GitTreeEntry] = []
        try:
            for entry in raw_entries:
                item = self._require_mapping(entry, "tree entry")
                parsed_entries.append(
                    GitTreeEntry(
                        path=str(item["path"]),
                        mode=str(item["mode"]),
                        entry_type=str(item["type"]),
                        sha=str(item["sha"]),
                        size=int(item["size"]) if item.get("size") is not None else None,
                    )
                )
            return GitTree(
                sha=str(data["sha"]),
                truncated=bool(data.get("truncated", False)),
                entries=tuple(parsed_entries),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise GitHubAPIError(f"GitHub returned malformed tree object: {exc}") from None

    def get_blob(self, full_name: str, blob_sha: str) -> bytes:
        data = self._require_mapping(
            self._request_json("GET", f"/repos/{full_name}/git/blobs/{blob_sha}"), "blob"
        )
        encoding = data.get("encoding")
        if encoding != "base64":
            raise GitHubAPIError(f"Unsupported GitHub blob encoding: {encoding!r}")
        content = data.get("content")
        if not isinstance(content, str):
            raise GitHubAPIError("GitHub returned malformed blob object missing base64 'content'.")
        try:
            return base64.b64decode(content, validate=False)
        except (binascii.Error, ValueError) as exc:
            raise GitHubAPIError(f"GitHub returned invalid base64 blob payload: {exc}") from None

    def compare_commits(
        self, full_name: str, base_commit: str, head_commit: str
    ) -> GitHubCompareResult:
        data = self._require_mapping(
            self._request_json("GET", f"/repos/{full_name}/compare/{base_commit}...{head_commit}"),
            "compare",
        )
        files = data.get("files")
        if not isinstance(files, list):
            raise GitHubAPIError("GitHub returned incomplete compare payload missing 'files' list.")
        try:
            changed = tuple(
                sorted(str(self._require_mapping(f, "compare file")["filename"]) for f in files)
            )
        except KeyError as exc:
            raise GitHubAPIError(f"GitHub returned malformed compare file entry: {exc}") from None
        return GitHubCompareResult(
            base_commit=base_commit,
            head_commit=head_commit,
            changed_files=changed,
            status=str(data.get("status") or ""),
        )

    @staticmethod
    def _build_clean_git_env(extra: Mapping[str, str] | None = None) -> dict[str, str]:
        cleaned = {
            k: v
            for k, v in os.environ.items()
            if k not in _DANGEROUS_GIT_ENV_VARS
            and not k.startswith(("GIT_TRACE", "GIT_CONFIG_KEY_", "GIT_CONFIG_VALUE_"))
        }
        cleaned["GIT_TERMINAL_PROMPT"] = "0"
        # Suppress user ~/.gitconfig and $XDG_CONFIG_HOME/git/config (e.g. url.*.insteadOf)
        # while preserving system-level Git TLS configuration (e.g. Windows schannel).
        cleaned["GIT_CONFIG_GLOBAL"] = os.devnull
        if extra:
            cleaned.update(extra)
        return cleaned

    def push_ref(
        self,
        full_name: str,
        *,
        local_repo_root: Path,
        local_ref: str,
        remote_branch: str,
        expected_commit: str,
    ) -> GitBranch:
        clean_base_env = self._build_clean_git_env()
        try:
            resolved_commit = subprocess.check_output(
                ["git", "-C", str(local_repo_root), "rev-parse", "--verify", f"{local_ref}^{{commit}}"],
                text=True,
                encoding="utf-8",
                stderr=subprocess.PIPE,
                env=clean_base_env,
            ).strip()
        except (subprocess.CalledProcessError, OSError) as err:
            raw_err = getattr(err, "stderr", None) or str(err)
            stderr = sanitize_error_message(raw_err)
            raise ValidationError(
                f"Failed to resolve local ref {local_ref!r}: {stderr}"
            ) from None
        if resolved_commit != expected_commit:
            raise ValidationError(
                f"Local ref {local_ref!r} resolved to {resolved_commit}, expected {expected_commit}."
            )

        token = self._token_provider()
        if not token:
            raise GitHubAuthError("GitHub token provider returned an empty token.", status_code=401)
        basic_raw = f"x-access-token:{token}".encode("utf-8")
        basic_b64 = base64.b64encode(basic_raw).decode("ascii")
        remote_url = f"https://github.com/{full_name}.git"
        env = self._build_clean_git_env(
            {
                "GIT_CONFIG_COUNT": "2",
                "GIT_CONFIG_KEY_0": "credential.helper",
                "GIT_CONFIG_VALUE_0": "",
                "GIT_CONFIG_KEY_1": "http.https://github.com/.extraheader",
                "GIT_CONFIG_VALUE_1": f"AUTHORIZATION: basic {basic_b64}",
            }
        )
        cmd = [
            "git",
            "-C",
            str(local_repo_root),
            "push",
            remote_url,
            f"{expected_commit}:refs/heads/{remote_branch}",
        ]
        try:
            subprocess.run(cmd, check=True, capture_output=True, text=True, encoding="utf-8", env=env)
        except (subprocess.CalledProcessError, OSError) as err:
            raw_err = getattr(err, "stderr", None) or str(err)
            stderr = self._sanitize_with_secrets(raw_err, token, basic_b64)
            raise GitHubAPIError(
                f"Failed to push {local_ref} to {full_name}:{remote_branch}: {stderr}"
            ) from None

        remote_branch_state = self.get_branch(full_name, remote_branch)
        if remote_branch_state.commit_sha != expected_commit:
            raise GitHubAPIError(
                f"Remote branch {full_name}:{remote_branch} moved to "
                f"{remote_branch_state.commit_sha}, expected {expected_commit}."
            )
        return remote_branch_state

    def _decode_json_response(self, response: HttpResponse, endpoint: str) -> dict[str, Any]:
        try:
            data = json.loads(response.body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise GitHubAPIError(
                f"GitHub returned invalid JSON payload from {endpoint}: {exc}"
            ) from exc
        if not isinstance(data, Mapping):
            raise GitHubAPIError(
                f"Expected JSON object from {endpoint}, got {type(data).__name__}."
            )
        return dict(data)

    def has_app_access(self, full_name: str, app_slug: str) -> bool:
        if "/" not in full_name:
            raise ValidationError(f"Repository name must be '<owner>/<repo>', got {full_name!r}.")
        repo_owner = full_name.split("/", 1)[0].lower()
        next_url: str | None = "/user/installations?per_page=100"
        while next_url is not None:
            response = self._request_raw("GET", next_url)
            data = self._decode_json_response(response, next_url)
            installations = data.get("installations", [])
            if not isinstance(installations, list):
                raise GitHubAPIError("Expected 'installations' list in GitHub installations response.")
            for inst in installations:
                if not isinstance(inst, Mapping):
                    continue
                if inst.get("suspended_at") is not None:
                    continue
                if inst.get("app_slug") != app_slug:
                    continue
                account = inst.get("account")
                account_login = (
                    str(account.get("login") or "").lower()
                    if isinstance(account, Mapping)
                    else ""
                )
                if inst.get("repository_selection") == "all":
                    if account_login and account_login == repo_owner:
                        return True
                    continue
                if account_login and account_login != repo_owner:
                    continue
                if "id" not in inst or inst["id"] is None:
                    raise GitHubAPIError("GitHub returned malformed installation entry missing 'id'.")
                try:
                    inst_id = int(inst["id"])
                except (TypeError, ValueError) as exc:
                    raise GitHubAPIError(f"GitHub returned invalid installation id: {exc}") from None
                repos = self.list_installation_repositories(inst_id)
                if any(r.full_name.lower() == full_name.lower() for r in repos):
                    return True
            next_url = parse_next_link(_header_lookup(response.headers, "Link"))
        return False

    def list_installation_repositories(self, installation_id: int) -> list[GitHubRepo]:
        repos: list[GitHubRepo] = []
        next_url: str | None = f"/user/installations/{installation_id}/repositories?per_page=100"
        while next_url is not None:
            response = self._request_raw("GET", next_url)
            data = self._decode_json_response(response, next_url)
            repo_items = data.get("repositories", [])
            if not isinstance(repo_items, list):
                raise GitHubAPIError("Expected 'repositories' list in installation repositories response.")
            for item in repo_items:
                repos.append(self._to_repo(item))
            next_url = parse_next_link(_header_lookup(response.headers, "Link"))
        return repos

    def find_pr_by_head(self, full_name: str, head_branch: str) -> GitHubPullRequest | None:
        owner = full_name.split("/", 1)[0]
        encoded_head = urllib.parse.quote(f"{owner}:{head_branch}", safe=":")
        pages = self._request_paginated(
            f"/repos/{full_name}/pulls?state=all&head={encoded_head}&per_page=100"
        )
        if not pages:
            return None
        return self._to_pr(pages[0])

    def list_pull_requests(
        self, full_name: str, *, state: str = "all"
    ) -> list[GitHubPullRequest]:
        encoded_state = urllib.parse.quote(state, safe="")
        pages = self._request_paginated(
            f"/repos/{full_name}/pulls?state={encoded_state}&per_page=100"
        )
        return [self._to_pr(item) for item in pages]

    def create_pull_request(
        self,
        full_name: str,
        *,
        title: str,
        body: str,
        head: str,
        base: str = "main",
        draft: bool = False,
    ) -> GitHubPullRequest:
        data = self._request_json(
            "POST",
            f"/repos/{full_name}/pulls",
            payload={"title": title, "body": body, "head": head, "base": base, "draft": draft},
        )
        return self._to_pr(data)

    def close_pull_request(self, full_name: str, pr_number: int) -> GitHubPullRequest:
        data = self._request_json(
            "PATCH",
            f"/repos/{full_name}/pulls/{pr_number}",
            payload={"state": "closed"},
        )
        return self._to_pr(data)

    @staticmethod
    def _extract_actor(obj: Mapping[str, Any]) -> tuple[str | None, int | None, str | None]:
        user = obj.get("user")
        if not isinstance(user, Mapping):
            return None, None, None
        login = str(user["login"]) if user.get("login") is not None else None
        raw_id = user.get("id")
        user_id = int(raw_id) if raw_id is not None else None
        user_type = str(user["type"]) if user.get("type") is not None else None
        return login, user_id, user_type

    @classmethod
    def _to_pr_review(cls, data: Any) -> GitHubPullRequestReview:
        obj = cls._require_mapping(data, "pull request review")
        try:
            login, uid, utype = cls._extract_actor(obj)
            return GitHubPullRequestReview(
                review_id=int(obj["id"]),
                state=str(obj.get("state") or ""),
                body=str(obj.get("body") or ""),
                user_login=login,
                user_id=uid,
                user_type=utype,
                commit_id=str(obj["commit_id"]) if obj.get("commit_id") is not None else None,
                submitted_at=str(obj["submitted_at"]) if obj.get("submitted_at") is not None else None,
                html_url=str(obj.get("html_url") or ""),
                raw_payload=copy.deepcopy(dict(obj)),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise GitHubAPIError(f"GitHub returned malformed PR review object: {exc}") from None

    @classmethod
    def _to_review_comment(cls, data: Any) -> GitHubReviewComment:
        obj = cls._require_mapping(data, "review comment")
        try:
            login, uid, utype = cls._extract_actor(obj)
            raw_line = obj.get("line") if obj.get("line") is not None else obj.get("original_line")
            raw_rev_id = obj.get("pull_request_review_id")
            raw_reply_id = obj.get("in_reply_to_id")
            return GitHubReviewComment(
                comment_id=int(obj["id"]),
                body=str(obj.get("body") or ""),
                user_login=login,
                user_id=uid,
                user_type=utype,
                path=str(obj["path"]) if obj.get("path") is not None else None,
                line=int(raw_line) if raw_line is not None else None,
                commit_id=str(obj["commit_id"]) if obj.get("commit_id") is not None else None,
                pull_request_review_id=int(raw_rev_id) if raw_rev_id is not None else None,
                in_reply_to_id=int(raw_reply_id) if raw_reply_id is not None else None,
                created_at=str(obj["created_at"]) if obj.get("created_at") is not None else None,
                updated_at=str(obj["updated_at"]) if obj.get("updated_at") is not None else None,
                html_url=str(obj.get("html_url") or ""),
                raw_payload=copy.deepcopy(dict(obj)),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise GitHubAPIError(f"GitHub returned malformed review comment object: {exc}") from None

    @classmethod
    def _to_issue_comment(cls, data: Any) -> GitHubIssueComment:
        obj = cls._require_mapping(data, "issue comment")
        try:
            login, uid, utype = cls._extract_actor(obj)
            return GitHubIssueComment(
                comment_id=int(obj["id"]),
                body=str(obj.get("body") or ""),
                user_login=login,
                user_id=uid,
                user_type=utype,
                created_at=str(obj["created_at"]) if obj.get("created_at") is not None else None,
                updated_at=str(obj["updated_at"]) if obj.get("updated_at") is not None else None,
                html_url=str(obj.get("html_url") or ""),
                raw_payload=copy.deepcopy(dict(obj)),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise GitHubAPIError(f"GitHub returned malformed issue comment object: {exc}") from None

    @classmethod
    def _to_check_run(cls, data: Any) -> GitHubCheckRun:
        obj = cls._require_mapping(data, "check run")
        try:
            app_obj = obj.get("app")
            app_slug = (
                str(app_obj["slug"])
                if isinstance(app_obj, Mapping) and app_obj.get("slug") is not None
                else None
            )
            return GitHubCheckRun(
                check_run_id=int(obj["id"]),
                name=str(obj["name"]),
                status=str(obj["status"]),
                conclusion=str(obj["conclusion"]) if obj.get("conclusion") is not None else None,
                head_sha=str(obj["head_sha"]),
                app_slug=app_slug,
                started_at=str(obj["started_at"]) if obj.get("started_at") is not None else None,
                completed_at=str(obj["completed_at"]) if obj.get("completed_at") is not None else None,
                html_url=str(obj.get("html_url") or ""),
                raw_payload=copy.deepcopy(dict(obj)),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise GitHubAPIError(f"GitHub returned malformed check run object: {exc}") from None

    def list_pr_reviews(self, full_name: str, pr_number: int) -> list[GitHubPullRequestReview]:
        pages = self._request_paginated(
            f"/repos/{full_name}/pulls/{int(pr_number)}/reviews?per_page=100"
        )
        return [self._to_pr_review(item) for item in pages]

    def list_pr_review_comments(
        self, full_name: str, pr_number: int
    ) -> list[GitHubReviewComment]:
        pages = self._request_paginated(
            f"/repos/{full_name}/pulls/{int(pr_number)}/comments?per_page=100"
        )
        return [self._to_review_comment(item) for item in pages]

    def list_issue_comments(self, full_name: str, pr_number: int) -> list[GitHubIssueComment]:
        pages = self._request_paginated(
            f"/repos/{full_name}/issues/{int(pr_number)}/comments?per_page=100"
        )
        return [self._to_issue_comment(item) for item in pages]

    def list_check_runs_for_ref(self, full_name: str, ref: str) -> list[GitHubCheckRun]:
        encoded_ref = urllib.parse.quote(ref, safe="")
        next_url: str | None = f"/repos/{full_name}/commits/{encoded_ref}/check-runs?per_page=100"
        results: list[GitHubCheckRun] = []
        while next_url is not None:
            response = self._request_raw("GET", next_url)
            data = self._decode_json_response(response, next_url)
            items = data.get("check_runs")
            if not isinstance(items, list):
                raise GitHubAPIError(
                    f"Expected 'check_runs' list in GitHub response from {next_url}."
                )
            for item in items:
                results.append(self._to_check_run(item))
            next_url = parse_next_link(_header_lookup(response.headers, "Link"))
        return results


@dataclass
class _FakeRepoState:
    repo: GitHubRepo
    branches: dict[str, str] = field(default_factory=dict)
    commits: dict[str, GitCommit] = field(default_factory=dict)
    trees: dict[str, GitTree] = field(default_factory=dict)
    blobs: dict[str, bytes] = field(default_factory=dict)
    pull_requests: list[GitHubPullRequest] = field(default_factory=list)
    pr_reviews: dict[int, list[dict[str, Any]]] = field(default_factory=dict)
    review_comments: dict[int, list[dict[str, Any]]] = field(default_factory=dict)
    issue_comments: dict[int, list[dict[str, Any]]] = field(default_factory=dict)
    check_runs: list[dict[str, Any]] = field(default_factory=list)
    app_access: set[str] = field(default_factory=set)
    next_pr_number: int = 1
    next_event_id: int = 1000


class FakeGitHubClient:
    """Deterministic in-memory GitHubClient implementation for offline Phase 3 tests."""

    def __init__(
        self,
        *,
        default_owner: str = "test-owner",
        organizations: Iterable[str] = (),
    ) -> None:
        self.default_owner = default_owner
        self.organizations: set[str] = set(organizations)
        self.repos: dict[str, _FakeRepoState] = {}
        self.granted_apps_by_default: set[str] = set()
        self.calls: list[tuple[str, tuple[Any, ...]]] = []

    def _require_repo(self, full_name: str) -> _FakeRepoState:
        state = self.repos.get(full_name)
        if state is None:
            raise GitHubNotFoundError(f"Repository {full_name!r} not found.", status_code=404)
        return state

    def grant_app_access(self, full_name: str, app_slug: str) -> None:
        self._require_repo(full_name).app_access.add(app_slug)

    def revoke_app_access(self, full_name: str, app_slug: str) -> None:
        self._require_repo(full_name).app_access.discard(app_slug)

    def get_repo(self, owner: str, repo_name: str) -> GitHubRepo:
        self.calls.append(("get_repo", (owner, repo_name)))
        return self._require_repo(f"{owner}/{repo_name}").repo

    def create_private_repo(
        self, name: str, *, owner: str | None = None, description: str = ""
    ) -> GitHubRepo:
        target_owner = owner or self.default_owner
        self.calls.append(("create_private_repo", (name, target_owner)))
        if target_owner != self.default_owner and target_owner not in self.organizations:
            raise GitHubAuthError(
                f"Cannot create private repository under owner {target_owner!r}.",
                status_code=403,
            )
        full_name = f"{target_owner}/{name}"
        if full_name in self.repos:
            raise GitHubValidationError(f"Repository {full_name!r} already exists.", status_code=422)
        repo = GitHubRepo(
            owner=target_owner,
            name=name,
            full_name=full_name,
            private=True,
            default_branch="main",
            archived=False,
            html_url=f"https://github.com/{full_name}",
        )
        self.repos[full_name] = _FakeRepoState(
            repo=repo,
            app_access=set(self.granted_apps_by_default),
        )
        return repo

    def seed_repo_objects(
        self,
        full_name: str,
        *,
        commit: GitCommit,
        tree: GitTree,
        blobs: Mapping[str, bytes],
        branch: str | None = None,
    ) -> None:
        """Directly populate commits, trees, blobs, and optional branch in FakeGitHubClient."""
        state = self._require_repo(full_name)
        state.commits[commit.sha] = commit
        state.trees[tree.sha] = tree
        state.blobs.update(blobs)
        if branch is not None:
            state.branches[branch] = commit.sha

    def archive_repo(self, owner: str, repo_name: str) -> GitHubRepo:
        self.calls.append(("archive_repo", (owner, repo_name)))
        state = self._require_repo(f"{owner}/{repo_name}")
        archived = GitHubRepo(
            owner=state.repo.owner,
            name=state.repo.name,
            full_name=state.repo.full_name,
            private=state.repo.private,
            default_branch=state.repo.default_branch,
            archived=True,
            html_url=state.repo.html_url,
        )
        state.repo = archived
        return archived

    def delete_repo(self, owner: str, repo_name: str) -> None:
        self.calls.append(("delete_repo", (owner, repo_name)))
        full_name = f"{owner}/{repo_name}"
        self._require_repo(full_name)
        del self.repos[full_name]

    def get_branch(self, full_name: str, branch: str) -> GitBranch:
        state = self._require_repo(full_name)
        sha = state.branches.get(branch)
        if sha is None:
            raise GitHubNotFoundError(f"Branch {branch!r} not found in {full_name!r}.", status_code=404)
        return GitBranch(name=branch, commit_sha=sha)

    def list_branches(self, full_name: str) -> list[GitBranch]:
        state = self._require_repo(full_name)
        return [GitBranch(name=name, commit_sha=sha) for name, sha in sorted(state.branches.items())]

    def get_commit(self, full_name: str, commit_sha: str) -> GitCommit:
        state = self._require_repo(full_name)
        commit = state.commits.get(commit_sha)
        if commit is None:
            raise GitHubNotFoundError(f"Commit {commit_sha!r} not found.", status_code=404)
        return commit

    def get_tree(self, full_name: str, tree_sha: str, *, recursive: bool = True) -> GitTree:
        state = self._require_repo(full_name)
        tree = state.trees.get(tree_sha)
        if tree is None:
            raise GitHubNotFoundError(f"Tree {tree_sha!r} not found.", status_code=404)
        return tree

    def get_blob(self, full_name: str, blob_sha: str) -> bytes:
        state = self._require_repo(full_name)
        blob = state.blobs.get(blob_sha)
        if blob is None:
            raise GitHubNotFoundError(f"Blob {blob_sha!r} not found.", status_code=404)
        return blob

    def compare_commits(
        self, full_name: str, base_commit: str, head_commit: str
    ) -> GitHubCompareResult:
        state = self._require_repo(full_name)
        base_tree = state.trees[state.commits[base_commit].tree_sha]
        head_tree = state.trees[state.commits[head_commit].tree_sha]
        base_map = {e.path: e.sha for e in base_tree.entries if e.entry_type == "blob"}
        head_map = {e.path: e.sha for e in head_tree.entries if e.entry_type == "blob"}
        changed = tuple(
            sorted(
                path
                for path in set(base_map) | set(head_map)
                if base_map.get(path) != head_map.get(path)
            )
        )
        return GitHubCompareResult(
            base_commit=base_commit,
            head_commit=head_commit,
            changed_files=changed,
            status="ahead" if changed else "identical",
        )

    def push_ref(
        self,
        full_name: str,
        *,
        local_repo_root: Path,
        local_ref: str,
        remote_branch: str,
        expected_commit: str,
    ) -> GitBranch:
        self.calls.append(("push_ref", (full_name, local_ref, remote_branch, expected_commit)))
        state = self._require_repo(full_name)
        if state.repo.archived:
            raise GitHubValidationError(f"Repository {full_name!r} is archived.", status_code=422)
        commit_sha = subprocess.check_output(
            ["git", "-C", str(local_repo_root), "rev-parse", "--verify", f"{local_ref}^{{commit}}"],
            text=True,
            encoding="utf-8",
        ).strip()
        if commit_sha != expected_commit:
            raise ValidationError(
                f"Local ref {local_ref!r} resolved to {commit_sha}, expected {expected_commit}."
            )
        tree_sha = subprocess.check_output(
            ["git", "-C", str(local_repo_root), "rev-parse", f"{commit_sha}^{{tree}}"],
            text=True,
            encoding="utf-8",
        ).strip()
        raw_tree = subprocess.check_output(
            ["git", "-C", str(local_repo_root), "ls-tree", "-r", "-t", "--full-tree", commit_sha],
            text=True,
            encoding="utf-8",
        )
        entries: list[GitTreeEntry] = []
        blobs: dict[str, bytes] = {}
        for line in raw_tree.splitlines():
            if not line.strip():
                continue
            meta, path = line.split("\t", 1)
            mode, obj_type, sha = meta.split(" ", 2)
            if obj_type == "blob":
                blob_bytes = subprocess.check_output(
                    ["git", "-C", str(local_repo_root), "cat-file", "blob", sha]
                )
                blobs[sha] = blob_bytes
                size: int | None = len(blob_bytes)
            else:
                size = None
            entries.append(
                GitTreeEntry(
                    path=path,
                    mode=mode,
                    entry_type=obj_type,
                    sha=sha,
                    size=size,
                )
            )
        state.commits[commit_sha] = GitCommit(sha=commit_sha, tree_sha=tree_sha, message=f"Ref {local_ref}")
        state.trees[tree_sha] = GitTree(sha=tree_sha, truncated=False, entries=tuple(entries))
        state.blobs.update(blobs)
        state.branches[remote_branch] = commit_sha
        return GitBranch(name=remote_branch, commit_sha=commit_sha)

    def has_app_access(self, full_name: str, app_slug: str) -> bool:
        self.calls.append(("has_app_access", (full_name, app_slug)))
        state = self._require_repo(full_name)
        return app_slug in state.app_access

    def find_pr_by_head(self, full_name: str, head_branch: str) -> GitHubPullRequest | None:
        self.calls.append(("find_pr_by_head", (full_name, head_branch)))
        state = self._require_repo(full_name)
        for pr in state.pull_requests:
            if pr.head_ref == head_branch:
                return pr
        return None

    def list_pull_requests(
        self, full_name: str, *, state: str = "all"
    ) -> list[GitHubPullRequest]:
        repo_state = self._require_repo(full_name)
        if state == "all":
            return list(repo_state.pull_requests)
        return [pr for pr in repo_state.pull_requests if pr.state == state]

    def create_pull_request(
        self,
        full_name: str,
        *,
        title: str,
        body: str,
        head: str,
        base: str = "main",
        draft: bool = False,
    ) -> GitHubPullRequest:
        self.calls.append(("create_pull_request", (full_name, head, base)))
        state = self._require_repo(full_name)
        if state.repo.archived:
            raise GitHubValidationError(f"Repository {full_name!r} is archived.", status_code=422)
        if head not in state.branches or base not in state.branches:
            raise GitHubValidationError("Head or base branch does not exist.", status_code=422)
        for existing in state.pull_requests:
            if existing.head_ref == head and existing.base_ref == base and existing.state == "open":
                raise GitHubValidationError(
                    f"A pull request already exists for {head}.", status_code=422
                )
        number = state.next_pr_number
        state.next_pr_number += 1
        pr = GitHubPullRequest(
            number=number,
            html_url=f"https://github.com/{full_name}/pull/{number}",
            state="open",
            title=title,
            body=body,
            base_ref=base,
            head_ref=head,
            head_sha=state.branches[head],
            draft=draft,
            merged=False,
        )
        state.pull_requests.append(pr)
        return pr

    def close_pull_request(self, full_name: str, pr_number: int) -> GitHubPullRequest:
        state = self._require_repo(full_name)
        for idx, pr in enumerate(state.pull_requests):
            if pr.number == pr_number:
                closed = GitHubPullRequest(
                    number=pr.number,
                    html_url=pr.html_url,
                    state="closed",
                    title=pr.title,
                    body=pr.body,
                    base_ref=pr.base_ref,
                    head_ref=pr.head_ref,
                    head_sha=pr.head_sha,
                    draft=pr.draft,
                    merged=pr.merged,
                )
                state.pull_requests[idx] = closed
                return closed
        raise GitHubNotFoundError(f"PR #{pr_number} not found in {full_name!r}.", status_code=404)

    @staticmethod
    def _require_fake_pr(state: _FakeRepoState, pr_number: int) -> GitHubPullRequest:
        for pr in state.pull_requests:
            if pr.number == pr_number:
                return pr
        raise GitHubNotFoundError(
            f"PR #{pr_number} not found in {state.repo.full_name!r}.", status_code=404
        )

    def add_pr_review(
        self,
        full_name: str,
        pr_number: int,
        *,
        user_login: str | None,
        user_id: int | None = None,
        user_type: str | None = "Bot",
        state_value: str = "COMMENTED",
        body: str = "",
        commit_id: str | None = None,
        submitted_at: str | None = None,
        review_id: int | None = None,
    ) -> GitHubPullRequestReview:
        repo_state = self._require_repo(full_name)
        pr = self._require_fake_pr(repo_state, pr_number)
        if review_id is None:
            review_id = repo_state.next_event_id
            repo_state.next_event_id += 1
        user_payload = (
            {"login": user_login, "id": user_id or 1, "type": user_type or "Bot"}
            if user_login is not None
            else None
        )
        payload: dict[str, Any] = {
            "id": review_id,
            "state": state_value,
            "body": body,
            "commit_id": commit_id if commit_id is not None else pr.head_sha,
            "submitted_at": submitted_at,
            "html_url": f"https://github.com/{full_name}/pull/{pr_number}#pullrequestreview-{review_id}",
        }
        if user_payload is not None:
            payload["user"] = user_payload
        repo_state.pr_reviews.setdefault(pr_number, []).append(payload)
        return RestGitHubClient._to_pr_review(payload)

    def add_review_comment(
        self,
        full_name: str,
        pr_number: int,
        *,
        user_login: str | None,
        user_id: int | None = None,
        user_type: str | None = "Bot",
        body: str = "",
        path: str = "reports.py",
        line: int = 1,
        commit_id: str | None = None,
        pull_request_review_id: int | None = None,
        created_at: str | None = None,
        updated_at: str | None = None,
        comment_id: int | None = None,
    ) -> GitHubReviewComment:
        repo_state = self._require_repo(full_name)
        pr = self._require_fake_pr(repo_state, pr_number)
        if comment_id is None:
            comment_id = repo_state.next_event_id
            repo_state.next_event_id += 1
        payload: dict[str, Any] = {
            "id": comment_id,
            "body": body,
            "path": path,
            "line": line,
            "commit_id": commit_id if commit_id is not None else pr.head_sha,
            "pull_request_review_id": pull_request_review_id,
            "created_at": created_at,
            "updated_at": updated_at or created_at,
            "html_url": f"https://github.com/{full_name}/pull/{pr_number}#discussion_r{comment_id}",
        }
        if user_login is not None:
            payload["user"] = {"login": user_login, "id": user_id or 1, "type": user_type or "Bot"}
        repo_state.review_comments.setdefault(pr_number, []).append(payload)
        return RestGitHubClient._to_review_comment(payload)

    def update_review_comment(
        self,
        full_name: str,
        pr_number: int,
        comment_id: int,
        *,
        body: str,
        updated_at: str | None = None,
    ) -> GitHubReviewComment:
        repo_state = self._require_repo(full_name)
        for item in repo_state.review_comments.get(pr_number, []):
            if int(item["id"]) == comment_id:
                item["body"] = body
                if updated_at is not None:
                    item["updated_at"] = updated_at
                return RestGitHubClient._to_review_comment(item)
        raise GitHubNotFoundError(f"Review comment #{comment_id} not found.", status_code=404)

    def add_issue_comment(
        self,
        full_name: str,
        pr_number: int,
        *,
        user_login: str | None,
        user_id: int | None = None,
        user_type: str | None = "Bot",
        body: str = "",
        created_at: str | None = None,
        updated_at: str | None = None,
        comment_id: int | None = None,
    ) -> GitHubIssueComment:
        repo_state = self._require_repo(full_name)
        self._require_fake_pr(repo_state, pr_number)
        if comment_id is None:
            comment_id = repo_state.next_event_id
            repo_state.next_event_id += 1
        payload: dict[str, Any] = {
            "id": comment_id,
            "body": body,
            "created_at": created_at,
            "updated_at": updated_at or created_at,
            "html_url": f"https://github.com/{full_name}/pull/{pr_number}#issuecomment-{comment_id}",
        }
        if user_login is not None:
            payload["user"] = {"login": user_login, "id": user_id or 1, "type": user_type or "Bot"}
        repo_state.issue_comments.setdefault(pr_number, []).append(payload)
        return RestGitHubClient._to_issue_comment(payload)

    def update_issue_comment(
        self,
        full_name: str,
        pr_number: int,
        comment_id: int,
        *,
        body: str,
        updated_at: str | None = None,
    ) -> GitHubIssueComment:
        repo_state = self._require_repo(full_name)
        for item in repo_state.issue_comments.get(pr_number, []):
            if int(item["id"]) == comment_id:
                item["body"] = body
                if updated_at is not None:
                    item["updated_at"] = updated_at
                return RestGitHubClient._to_issue_comment(item)
        raise GitHubNotFoundError(f"Issue comment #{comment_id} not found.", status_code=404)

    def add_check_run(
        self,
        full_name: str,
        *,
        head_sha: str,
        name: str,
        status: str = "completed",
        conclusion: str | None = "success",
        app_slug: str | None = None,
        started_at: str | None = None,
        completed_at: str | None = None,
        check_run_id: int | None = None,
    ) -> GitHubCheckRun:
        repo_state = self._require_repo(full_name)
        if check_run_id is None:
            check_run_id = repo_state.next_event_id
            repo_state.next_event_id += 1
        payload: dict[str, Any] = {
            "id": check_run_id,
            "name": name,
            "status": status,
            "conclusion": conclusion,
            "head_sha": head_sha,
            "started_at": started_at,
            "completed_at": completed_at,
            "html_url": f"https://github.com/{full_name}/runs/{check_run_id}",
        }
        if app_slug is not None:
            payload["app"] = {"slug": app_slug}
        repo_state.check_runs.append(payload)
        return RestGitHubClient._to_check_run(payload)

    def update_check_run(
        self,
        full_name: str,
        check_run_id: int,
        *,
        status: str,
        conclusion: str | None = None,
        completed_at: str | None = None,
    ) -> GitHubCheckRun:
        repo_state = self._require_repo(full_name)
        for item in repo_state.check_runs:
            if int(item["id"]) == check_run_id:
                item["status"] = status
                item["conclusion"] = conclusion
                if completed_at is not None:
                    item["completed_at"] = completed_at
                return RestGitHubClient._to_check_run(item)
        raise GitHubNotFoundError(f"Check run #{check_run_id} not found.", status_code=404)

    def list_pr_reviews(self, full_name: str, pr_number: int) -> list[GitHubPullRequestReview]:
        self.calls.append(("list_pr_reviews", (full_name, pr_number)))
        repo_state = self._require_repo(full_name)
        self._require_fake_pr(repo_state, pr_number)
        return [
            RestGitHubClient._to_pr_review(item)
            for item in repo_state.pr_reviews.get(pr_number, [])
        ]

    def list_pr_review_comments(
        self, full_name: str, pr_number: int
    ) -> list[GitHubReviewComment]:
        self.calls.append(("list_pr_review_comments", (full_name, pr_number)))
        repo_state = self._require_repo(full_name)
        self._require_fake_pr(repo_state, pr_number)
        return [
            RestGitHubClient._to_review_comment(item)
            for item in repo_state.review_comments.get(pr_number, [])
        ]

    def list_issue_comments(self, full_name: str, pr_number: int) -> list[GitHubIssueComment]:
        self.calls.append(("list_issue_comments", (full_name, pr_number)))
        repo_state = self._require_repo(full_name)
        self._require_fake_pr(repo_state, pr_number)
        return [
            RestGitHubClient._to_issue_comment(item)
            for item in repo_state.issue_comments.get(pr_number, [])
        ]

    def list_check_runs_for_ref(self, full_name: str, ref: str) -> list[GitHubCheckRun]:
        self.calls.append(("list_check_runs_for_ref", (full_name, ref)))
        repo_state = self._require_repo(full_name)
        resolved_sha = repo_state.branches.get(ref, ref)
        return [
            RestGitHubClient._to_check_run(item)
            for item in repo_state.check_runs
            if item.get("head_sha") == resolved_sha
        ]
