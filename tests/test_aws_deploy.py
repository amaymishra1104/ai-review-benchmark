"""Tests for aws/deploy.py packaging, smoke checks, validation, and mocked AWS operations."""

import argparse
import json
from pathlib import Path
import subprocess
from typing import Any

import pytest

from aws import deploy


class TestInputValidation:
    @pytest.mark.parametrize(
        "stack",
        ["ai-review-bench", "Stack1", "a", "A" + "1" * 63],
    )
    def test_validate_stack_name_accepts_valid_names(self, stack: str) -> None:
        assert deploy.validate_stack_name(stack) == stack

    @pytest.mark.parametrize(
        "stack",
        ["", "1stack", "-stack", "bad_stack", "a" * 65],
    )
    def test_validate_stack_name_rejects_invalid_names(self, stack: str) -> None:
        with pytest.raises(ValueError, match="stack name"):
            deploy.validate_stack_name(stack)

    @pytest.mark.parametrize(
        "region",
        [
            "us-east-1",
            "eu-central-2",
            "us-gov-west-1",
            "eusc-de-east-1",
            "cn-north-1",
            "us-iso-east-1",
            "us-isof-south-1",
        ],
    )
    def test_validate_region_accepts_valid_regions(self, region: str) -> None:
        assert deploy.validate_region(region) == region

    @pytest.mark.parametrize(
        "region",
        ["", "us", "us-east", "US-EAST-1", "us east 1", "-us-east-1", "us-east-1-"],
    )
    def test_validate_region_rejects_invalid_regions(self, region: str) -> None:
        with pytest.raises(ValueError, match="region"):
            deploy.validate_region(region)

    @pytest.mark.parametrize(
        "role_arn",
        [
            "arn:aws:iam::123456789012:role/ai-review-runtime",
            "arn:aws-us-gov:iam::123456789012:role/service-role/bench",
            "arn:aws-eusc:iam::123456789012:role/runtime",
            "arn:aws-iso-e:iam::123456789012:role/runtime",
            "arn:aws-iso-f:iam::123456789012:role/runtime",
            "arn:aws-cn:iam::123456789012:role/runtime",
        ],
    )
    def test_validate_role_arn_accepts_valid_arns(self, role_arn: str) -> None:
        assert deploy.validate_role_arn(role_arn) == role_arn

    @pytest.mark.parametrize(
        "role_arn",
        [
            "",
            "not-an-arn",
            "arn:aws:iam::12345:role/short-account",
            "arn:aws:iam::123456789012:user/wrong-type",
            "arn:gcp:iam::123456789012:role/bad-partition",
            "arn:aws-:iam::123456789012:role/trailing-hyphen",
        ],
    )
    def test_validate_role_arn_rejects_invalid_arns(self, role_arn: str) -> None:
        with pytest.raises(ValueError, match="IAM role ARN"):
            deploy.validate_role_arn(role_arn)


class TestPackagingAndSmoke:
    def test_package_embeds_commit_migrations_and_handler_within_cfn_limit(self) -> None:
        commit = deploy.revision()
        raw = deploy.package(commit)
        template = json.loads(raw)

        assert len(raw.encode("utf-8")) <= deploy.MAX_INLINE_TEMPLATE_BYTES
        code = template["Resources"]["ReportFunction"]["Properties"]["Code"]["ZipFile"]
        assert f"SOURCE_COMMIT = {commit!r}" in code
        assert "reports.py" in code
        assert "migrations/001_initial.sql" in code
        assert "def handler(event, context):" in code

    def test_package_rejects_template_exceeding_inline_byte_limit(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def fake_git(*args: str) -> str:
            if args[:2] == ("ls-tree", "-r"):
                return "migrations/001_initial.sql\n"
            if args[0] == "show":
                path = args[1].split(":", 1)[1]
                if path == "aws/stack.json":
                    return (deploy.ROOT / "aws" / "stack.json").read_text(encoding="utf-8")
                if path == "reports.py":
                    return "# " + ("x" * deploy.MAX_INLINE_TEMPLATE_BYTES)
                return ""
            raise AssertionError(f"Unexpected git args: {args}")

        monkeypatch.setattr(deploy, "git", fake_git)
        with pytest.raises(ValueError, match="51,200-byte"):
            deploy.package("abc123")

    def test_package_rejects_missing_migrations(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(deploy, "git", lambda *args: "")
        with pytest.raises(ValueError, match="No SQL migrations"):
            deploy.package("abc123")

    def test_package_rejects_malformed_cloudformation_template(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def fake_git_bad_json(*args: str) -> str:
            if args[:2] == ("ls-tree", "-r"):
                return "migrations/001_initial.sql\n"
            if args[0] == "show" and args[1].endswith(":aws/stack.json"):
                return "{invalid json"
            return ""

        monkeypatch.setattr(deploy, "git", fake_git_bad_json)
        with pytest.raises(ValueError, match="Invalid JSON in aws/stack.json"):
            deploy.package("abc123")

        def fake_git_missing_code(*args: str) -> str:
            if args[:2] == ("ls-tree", "-r"):
                return "migrations/001_initial.sql\n"
            if args[0] == "show" and args[1].endswith(":aws/stack.json"):
                return '{"Resources": {"ReportFunction": {"Properties": {}}}}'
            return ""

        monkeypatch.setattr(deploy, "git", fake_git_missing_code)
        with pytest.raises(ValueError, match="Resources.ReportFunction.Properties.Code"):
            deploy.package("abc123")

    def test_smoke_executes_packaged_lambda_in_isolated_interpreter(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        commit = deploy.revision()
        template_path = tmp_path / "stack.json"
        template_path.write_text(deploy.package(commit), encoding="utf-8")

        deploy.smoke(template_path, commit)

        output = json.loads(capsys.readouterr().out)
        assert output == {
            "commit": commit,
            "report": "Weekly orders",
            "delivered_this_run": 1,
            "receipt_at": 101,
            "summary": {"delivered": 1, "pending": 0},
            "request_id": "local-smoke",
        }

    def test_smoke_rejects_malformed_template(self, tmp_path: Path) -> None:
        bad_path = tmp_path / "bad.json"
        bad_path.write_text('{"Resources": {}}', encoding="utf-8")

        with pytest.raises(ValueError, match="Invalid packaged CloudFormation template"):
            deploy.smoke(bad_path, "deadbeef")

    def test_verify_response_validates_expected_fields(self) -> None:
        valid = {
            "commit": "abc123",
            "request_id": "req-1",
            "report": "Weekly orders",
            "delivered_this_run": 1,
            "receipt_at": 101,
            "summary": {"delivered": 1, "pending": 0},
        }
        deploy.verify_response(valid, "abc123")

        with pytest.raises(ValueError, match="verification failed"):
            deploy.verify_response({**valid, "commit": "other"}, "abc123")

        with pytest.raises(ValueError, match="verification failed"):
            deploy.verify_response({**valid, "request_id": ""}, "abc123")

        with pytest.raises(ValueError, match="verification failed"):
            deploy.verify_response(
                {**valid, "summary": {"delivered": 1, "pending": 0, "total": 1}},
                "abc123",
            )


class TestMockedAwsOperations:
    @staticmethod
    def _deploy_args() -> argparse.Namespace:
        return argparse.Namespace(
            stack="ai-review-bench",
            region="us-east-1",
            role_arn="arn:aws:iam::123456789012:role/ai-review-runtime",
        )

    def test_existing_stack_handles_missing_and_tag_mismatch(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        args = self._deploy_args()

        def raise_missing(region: str, *cmd: str) -> None:
            raise subprocess.CalledProcessError(
                255,
                "aws",
                stderr="An error occurred (ValidationError) when calling DescribeStacks: "
                "Stack with id ai-review-bench does not exist",
            )

        monkeypatch.setattr(deploy, "aws", raise_missing)
        assert deploy.existing_stack(args) is None

        monkeypatch.setattr(
            deploy,
            "aws",
            lambda region, *cmd: {"Stacks": [{"StackId": "id-1", "Tags": []}]},
        )
        with pytest.raises(ValueError, match="Application tag"):
            deploy.existing_stack(args)

    def test_existing_stack_handles_empty_stacks_and_access_denied(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        args = self._deploy_args()

        monkeypatch.setattr(deploy, "aws", lambda region, *cmd: {"Stacks": []})
        assert deploy.existing_stack(args) is None

        def raise_access_denied(region: str, *cmd: str) -> None:
            raise subprocess.CalledProcessError(
                255,
                "aws",
                stderr="An error occurred (AccessDenied) when calling DescribeStacks: Access denied",
            )

        monkeypatch.setattr(deploy, "aws", raise_access_denied)
        with pytest.raises(subprocess.CalledProcessError) as exc_info:
            deploy.existing_stack(args)
        assert "AccessDenied" in exc_info.value.stderr

    def test_aws_wrapper_handles_json_empty_invalid_and_cli_errors(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        recorded: list[list[str]] = []

        def fake_run_valid(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
            recorded.append(cmd)
            assert kwargs["encoding"] == "utf-8"
            assert kwargs["check"] is True
            return subprocess.CompletedProcess(cmd, 0, stdout='{"Stacks": []}\n', stderr="")

        monkeypatch.setattr(deploy.subprocess, "run", fake_run_valid)
        assert deploy.aws("us-east-1", "cloudformation", "describe-stacks") == {"Stacks": []}
        assert recorded[0][:6] == [
            "aws",
            "--no-cli-pager",
            "--region",
            "us-east-1",
            "--output",
            "json",
        ]

        monkeypatch.setattr(
            deploy.subprocess,
            "run",
            lambda cmd, **kwargs: subprocess.CompletedProcess(cmd, 0, stdout="   \n", stderr=""),
        )
        assert deploy.aws("us-east-1", "cloudformation", "delete-stack") is None

        monkeypatch.setattr(
            deploy.subprocess,
            "run",
            lambda cmd, **kwargs: subprocess.CompletedProcess(cmd, 0, stdout="{bad-json", stderr=""),
        )
        with pytest.raises(ValueError, match="invalid JSON"):
            deploy.aws("us-east-1", "cloudformation", "describe-stacks")

        def fake_run_fail(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
            raise subprocess.CalledProcessError(255, cmd, stderr="boom")

        monkeypatch.setattr(deploy.subprocess, "run", fake_run_fail)
        with pytest.raises(subprocess.CalledProcessError):
            deploy.aws("us-east-1", "cloudformation", "describe-stacks")

    def test_deploy_creates_new_stack_when_absent(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls: list[tuple[str, ...]] = []

        def fake_aws(region: str, *cmd: str) -> dict[str, Any] | None:
            calls.append(cmd)
            return None

        monkeypatch.setattr(deploy, "existing_stack", lambda args: None)
        monkeypatch.setattr(deploy, "package", lambda commit: "{}")
        monkeypatch.setattr(deploy, "aws", fake_aws)

        deploy.deploy(self._deploy_args(), "commit-1")

        assert calls[0][:2] == ("cloudformation", "create-stack")
        assert "--on-failure" in calls[0]
        assert calls[1] == (
            "cloudformation",
            "wait",
            "stack-create-complete",
            "--stack-name",
            "ai-review-bench",
        )

    def test_deploy_updates_existing_complete_stack_and_waits(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls: list[tuple[str, ...]] = []

        def fake_aws(region: str, *cmd: str) -> dict[str, Any] | None:
            calls.append(cmd)
            return None

        monkeypatch.setattr(
            deploy,
            "existing_stack",
            lambda args: {
                "StackId": "stack-id",
                "StackStatus": "CREATE_COMPLETE",
                "Tags": [deploy.OWNER_TAG],
            },
        )
        monkeypatch.setattr(deploy, "package", lambda commit: "{}")
        monkeypatch.setattr(deploy, "aws", fake_aws)

        deploy.deploy(self._deploy_args(), "commit-1")

        assert calls[0][:2] == ("cloudformation", "update-stack")
        assert "--on-failure" not in calls[0]
        assert calls[1] == (
            "cloudformation",
            "wait",
            "stack-update-complete",
            "--stack-name",
            "ai-review-bench",
        )

    def test_deploy_deletes_and_recreates_rollback_complete_stack(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls: list[tuple[str, ...]] = []

        def fake_aws(region: str, *cmd: str) -> dict[str, Any] | None:
            calls.append(cmd)
            return None

        monkeypatch.setattr(
            deploy,
            "existing_stack",
            lambda args: {
                "StackId": "arn:aws:cloudformation:us-east-1:123456789012:stack/ai-review-bench/1",
                "StackStatus": "ROLLBACK_COMPLETE",
                "Tags": [deploy.OWNER_TAG],
            },
        )
        monkeypatch.setattr(deploy, "package", lambda commit: "{}")
        monkeypatch.setattr(deploy, "aws", fake_aws)

        deploy.deploy(self._deploy_args(), "commit-1")

        assert [c[:2] for c in calls] == [
            ("cloudformation", "delete-stack"),
            ("cloudformation", "wait"),
            ("cloudformation", "create-stack"),
            ("cloudformation", "wait"),
        ]
        assert calls[1][2] == "stack-delete-complete"
        assert calls[3][2] == "stack-create-complete"

    def test_deploy_rejects_in_progress_or_failed_stack_states(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            deploy,
            "existing_stack",
            lambda args: {
                "StackId": "stack-id",
                "StackStatus": "DELETE_FAILED",
                "Tags": [deploy.OWNER_TAG],
            },
        )
        with pytest.raises(ValueError, match="DELETE_FAILED"):
            deploy.deploy(self._deploy_args(), "commit-1")

    def test_deploy_handles_noop_update(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        def fake_aws(region: str, *cmd: str) -> None:
            raise subprocess.CalledProcessError(
                255, "aws", stderr="ValidationError: No updates are to be performed."
            )

        monkeypatch.setattr(
            deploy,
            "existing_stack",
            lambda args: {
                "StackId": "stack-id",
                "StackStatus": "CREATE_COMPLETE",
                "Tags": [deploy.OWNER_TAG],
            },
        )
        monkeypatch.setattr(deploy, "package", lambda commit: "{}")
        monkeypatch.setattr(deploy, "aws", fake_aws)

        deploy.deploy(self._deploy_args(), "commit-1")
        assert "already has this template" in capsys.readouterr().out

    def test_verify_invokes_lambda_and_checks_response_payload(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        args = argparse.Namespace(stack="ai-review-bench", region="us-east-1")
        payload = {
            "commit": "commit-1",
            "request_id": "aws-req-123",
            "report": "Weekly orders",
            "delivered_this_run": 1,
            "receipt_at": 101,
            "summary": {"delivered": 1, "pending": 0},
        }

        def fake_aws(region: str, *cmd: str) -> dict[str, Any]:
            output_file = Path(cmd[-1])
            output_file.write_text(json.dumps(payload), encoding="utf-8")
            return {"StatusCode": 200}

        monkeypatch.setattr(deploy, "aws", fake_aws)
        deploy.verify(args, "commit-1")

        def fake_aws_error(region: str, *cmd: str) -> dict[str, Any]:
            output_file = Path(cmd[-1])
            output_file.write_text('{"errorMessage": "boom"}', encoding="utf-8")
            return {"StatusCode": 200, "FunctionError": "Unhandled"}

        monkeypatch.setattr(deploy, "aws", fake_aws_error)
        with pytest.raises(ValueError, match="Lambda invocation failed"):
            deploy.verify(args, "commit-1")

    def test_delete_handles_absent_and_present_stacks(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        args = argparse.Namespace(stack="ai-review-bench", region="us-east-1")
        calls: list[tuple[str, ...]] = []

        monkeypatch.setattr(deploy, "existing_stack", lambda a: None)
        deploy.delete(args)
        assert "is absent" in capsys.readouterr().out

        monkeypatch.setattr(
            deploy,
            "existing_stack",
            lambda a: {"StackId": "stack-arn-1", "Tags": [deploy.OWNER_TAG]},
        )
        monkeypatch.setattr(deploy, "aws", lambda region, *cmd: calls.append(cmd) or None)
        deploy.delete(args)
        assert calls == [
            ("cloudformation", "delete-stack", "--stack-name", "stack-arn-1"),
            ("cloudformation", "wait", "stack-delete-complete", "--stack-name", "stack-arn-1"),
        ]


class TestCliMain:
    @pytest.mark.parametrize(
        "argv",
        [
            ["deploy.py", "delete", "--stack", "1bad", "--region", "us-east-1"],
            ["deploy.py", "verify", "--stack", "ai-review-bench", "--region", "BAD_REGION"],
            [
                "deploy.py",
                "deploy",
                "--stack",
                "ai-review-bench",
                "--region",
                "us-east-1",
                "--role-arn",
                "not-an-arn",
            ],
        ],
    )
    def test_main_rejects_invalid_cli_arguments(
        self, argv: list[str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr("sys.argv", argv)
        with pytest.raises(SystemExit) as exc_info:
            deploy.main()
        assert exc_info.value.code == 2

    def test_main_dispatches_package_and_smoke(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        template_path = tmp_path / "stack.json"

        monkeypatch.setattr(
            "sys.argv", ["deploy.py", "package", "--output", str(template_path)]
        )
        deploy.main()
        assert template_path.exists()

        monkeypatch.setattr(
            "sys.argv", ["deploy.py", "smoke", "--template", str(template_path)]
        )
        deploy.main()
        smoke_out = json.loads(capsys.readouterr().out)
        assert smoke_out["request_id"] == "local-smoke"

    def test_main_dispatches_deploy_verify_and_delete(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        commit = deploy.revision()
        aws_commands: list[tuple[str, tuple[str, ...]]] = []

        def fake_aws(region: str, *cmd: str) -> dict[str, Any] | None:
            aws_commands.append((region, cmd))
            if cmd[:2] == ("cloudformation", "describe-stacks"):
                raise subprocess.CalledProcessError(
                    255,
                    "aws",
                    stderr="An error occurred (ValidationError): "
                    "Stack with id custom-stack does not exist",
                )
            if cmd[:2] == ("lambda", "invoke"):
                Path(cmd[-1]).write_text(
                    json.dumps(
                        {
                            "commit": commit,
                            "request_id": "aws-req-1",
                            "report": "Weekly orders",
                            "delivered_this_run": 1,
                            "receipt_at": 101,
                            "summary": {"delivered": 1, "pending": 0},
                        }
                    ),
                    encoding="utf-8",
                )
                return {"StatusCode": 200}
            return None

        monkeypatch.setattr(deploy, "aws", fake_aws)

        monkeypatch.setattr(
            "sys.argv",
            [
                "deploy.py",
                "deploy",
                "--stack",
                "custom-stack",
                "--region",
                "eusc-de-east-1",
                "--role-arn",
                "arn:aws-eusc:iam::123456789012:role/bench-runtime",
            ],
        )
        deploy.main()
        assert ("eusc-de-east-1", ("cloudformation", "create-stack")) == (
            aws_commands[1][0],
            aws_commands[1][1][:2],
        )
        capsys.readouterr()

        monkeypatch.setattr(
            "sys.argv",
            ["deploy.py", "verify", "--stack", "custom-stack", "--region", "eusc-de-east-1"],
        )
        deploy.main()
        verify_out = json.loads(capsys.readouterr().out)
        assert verify_out["request_id"] == "aws-req-1"
        assert verify_out["commit"] == commit

        monkeypatch.setattr(
            "sys.argv",
            ["deploy.py", "delete", "--stack", "custom-stack", "--region", "eusc-de-east-1"],
        )
        deploy.main()
        assert any(cmd[:2] == ("cloudformation", "describe-stacks") for _, cmd in aws_commands)
