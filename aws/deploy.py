"""Package, deploy and invoke the benchmark workload. Requires Git and AWS CLI v2."""

import argparse
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
OWNER_TAG = {"Key": "Application", "Value": "ai-review-benchmarks"}
REQUEST = {"report": "Weekly orders", "scheduled_at": 100, "queue": "reports", "run_at": 101}
MAX_INLINE_TEMPLATE_BYTES = 51200

STACK_NAME_RE = re.compile(r"[A-Za-z][A-Za-z0-9-]{0,63}")
AWS_REGION_RE = re.compile(r"[a-z]{2,}(?:-[a-z]+)+-\d+")
IAM_ROLE_ARN_RE = re.compile(r"arn:aws(?:-[a-z0-9]+)*:iam::\d{12}:role/[\w+=,.@/-]+")
UPDATABLE_STACK_STATUSES = {
    "CREATE_COMPLETE",
    "UPDATE_COMPLETE",
    "UPDATE_ROLLBACK_COMPLETE",
    "IMPORT_COMPLETE",
    "IMPORT_ROLLBACK_COMPLETE",
}


def validate_stack_name(stack: str) -> str:
    if not STACK_NAME_RE.fullmatch(stack):
        raise ValueError(
            "Choose a stack name of up to 64 letters, digits and hyphens starting with a letter."
        )
    return stack


def validate_region(region: str) -> str:
    if not AWS_REGION_RE.fullmatch(region):
        raise ValueError(f"Invalid AWS region name: {region!r}.")
    return region


def validate_role_arn(role_arn: str) -> str:
    if not IAM_ROLE_ARN_RE.fullmatch(role_arn):
        raise ValueError(f"Invalid IAM role ARN: {role_arn!r}.")
    return role_arn


def git(*args: str) -> str:
    return subprocess.check_output(["git", "-C", str(ROOT), *args], text=True, encoding="utf-8")


def revision() -> str:
    return git("rev-parse", "--verify", "HEAD^{commit}").strip()


def package(commit: str) -> str:
    def source(path: str) -> str:
        return git("show", f"{commit}:{path}")

    migrations = sorted(git("ls-tree", "-r", "--name-only", commit, "migrations/").splitlines())
    if not migrations:
        raise ValueError(f"No SQL migrations found in commit {commit}.")
    files = {path: source(path) for path in ["reports.py", *migrations]}
    # CloudFormation packages inline Python as index.py. Materialize the original
    # app layout once per cold start so reports.migrate() can find its SQL files.
    loader = f"""import sys
import tempfile
from pathlib import Path

SOURCE_COMMIT = {commit!r}
app = Path(tempfile.mkdtemp())
for name, body in {files!r}.items():
    dest = app / name
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(body, encoding="utf-8")
sys.path.insert(0, str(app))

"""
    try:
        template = json.loads(source("aws/stack.json"))
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid JSON in aws/stack.json at {commit}: {error}") from error
    try:
        code_props = template["Resources"]["ReportFunction"]["Properties"]["Code"]
    except (KeyError, TypeError) as error:
        raise ValueError(
            "aws/stack.json must define Resources.ReportFunction.Properties.Code."
        ) from error
    code_props["ZipFile"] = loader + source("aws/handler.py")
    body = json.dumps(template, indent=2) + "\n"
    if len(body.encode("utf-8")) > MAX_INLINE_TEMPLATE_BYTES:
        raise ValueError("The fixture exceeds CloudFormation's 51,200-byte inline template limit.")
    return body


def verify_response(response: dict[str, Any], commit: str) -> None:
    expected = {
        "commit": commit,
        "report": REQUEST["report"],
        "delivered_this_run": 1,
        "receipt_at": REQUEST["run_at"],
        "summary": {"delivered": 1, "pending": 0},
    }
    if not response.get("request_id") or any(response.get(k) != v for k, v in expected.items()):
        raise ValueError(f"Deployment verification failed for {commit}: {response}")
    print(json.dumps(response, indent=2))


def smoke(path: Path, commit: str) -> None:
    try:
        template = json.loads(path.read_text(encoding="utf-8"))
        code = template["Resources"]["ReportFunction"]["Properties"]["Code"]["ZipFile"]
    except (json.JSONDecodeError, KeyError, TypeError) as error:
        raise ValueError(f"Invalid packaged CloudFormation template in {path}: {error}") from error
    if not isinstance(code, str) or not code.strip():
        raise ValueError(f"Packaged template {path} is missing inline Lambda code.")
    with tempfile.TemporaryDirectory() as tmp:
        entry = Path(tmp) / "index.py"
        entry.write_text(code, encoding="utf-8")
        # A fresh interpreter reproduces Lambda's cold import with no application
        # checkout on sys.path. All extracted files go into the disposable directory.
        driver = """
import json
import runpy
import sys
import tempfile
from types import SimpleNamespace

tempfile.tempdir, entry, payload = sys.argv[1:]
handler = runpy.run_path(entry)["handler"]
response = handler(json.loads(payload), SimpleNamespace(aws_request_id="local-smoke"))
print(json.dumps(response))
"""
        child = subprocess.run(
            [sys.executable, "-I", "-c", driver, tmp, str(entry), json.dumps(REQUEST)],
            check=True,
            text=True,
            encoding="utf-8",
            stdout=subprocess.PIPE,
        )
        try:
            payload = json.loads(child.stdout)
        except json.JSONDecodeError as error:
            raise ValueError(f"Smoke handler returned invalid JSON: {child.stdout!r}") from error
        verify_response(payload, commit)


def aws(region: str, *args: str) -> dict[str, Any] | None:
    result = subprocess.run(
        ["aws", "--no-cli-pager", "--region", region, "--output", "json", *args],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    if not result.stdout.strip():
        return None
    try:
        return json.loads(result.stdout)
    except json.JSONDecodeError as error:
        raise ValueError(f"AWS CLI returned invalid JSON for {args!r}: {error}") from error


def existing_stack(args: argparse.Namespace) -> dict[str, Any] | None:
    try:
        response = aws(args.region, "cloudformation", "describe-stacks", "--stack-name", args.stack)
    except subprocess.CalledProcessError as error:
        stderr = error.stderr or ""
        if "(ValidationError)" in stderr and f"Stack with id {args.stack} does not exist" in stderr:
            return None
        raise
    stacks = (response or {}).get("Stacks") or []
    if not stacks:
        return None
    stack = stacks[0]
    if OWNER_TAG not in stack.get("Tags", []):
        raise ValueError(f"Stack {args.stack} already exists without the challenge's Application tag.")
    return stack


def deploy(args: argparse.Namespace, commit: str) -> None:
    validate_stack_name(args.stack)
    validate_region(args.region)
    validate_role_arn(args.role_arn)
    stack = existing_stack(args)
    if stack is not None:
        status = stack.get("StackStatus", "UNKNOWN")
        if status == "ROLLBACK_COMPLETE":
            stack_id = stack["StackId"]
            print(f"Removing failed ROLLBACK_COMPLETE stack {args.stack} before recreating.")
            aws(args.region, "cloudformation", "delete-stack", "--stack-name", stack_id)
            aws(args.region, "cloudformation", "wait", "stack-delete-complete", "--stack-name", stack_id)
            stack = None
        elif status not in UPDATABLE_STACK_STATUSES:
            raise ValueError(
                f"Stack {args.stack} is in state {status} and cannot be updated; "
                "inspect CloudFormation events or delete it first."
            )
    operation = "update" if stack else "create"
    with tempfile.TemporaryDirectory() as tmp:
        artifact = Path(tmp) / "stack.json"
        artifact.write_text(package(commit), encoding="utf-8")
        try:
            aws(
                args.region,
                "cloudformation",
                f"{operation}-stack",
                "--stack-name",
                args.stack,
                "--template-body",
                f"file://{artifact}",
                "--parameters",
                f"ParameterKey=RuntimeRole,ParameterValue={args.role_arn}",
                "--tags",
                json.dumps([OWNER_TAG]),
                *([] if stack else ["--on-failure", "DELETE"]),
            )
        except subprocess.CalledProcessError as error:
            stderr = error.stderr or ""
            if operation == "update" and "No updates are to be performed" in stderr:
                print(f"{args.stack} already has this template.")
                return
            raise
    aws(args.region, "cloudformation", "wait", f"stack-{operation}-complete", "--stack-name", args.stack)
    print(f"Deployed {commit} to {args.stack} in {args.region}.")


def verify(args: argparse.Namespace, commit: str) -> None:
    validate_stack_name(args.stack)
    validate_region(args.region)
    with tempfile.TemporaryDirectory() as tmp:
        response = Path(tmp) / "response.json"
        invocation = aws(
            args.region,
            "lambda",
            "invoke",
            "--function-name",
            args.stack,
            "--cli-binary-format",
            "raw-in-base64-out",
            "--payload",
            json.dumps(REQUEST),
            str(response),
        )
        raw_body = response.read_text(encoding="utf-8") if response.exists() else ""
        if not invocation or invocation.get("StatusCode") != 200 or invocation.get("FunctionError"):
            raise ValueError(f"Lambda invocation failed: {invocation} {raw_body}")
        try:
            payload = json.loads(raw_body)
        except json.JSONDecodeError as error:
            raise ValueError(f"Lambda returned invalid JSON: {raw_body!r}") from error
        verify_response(payload, commit)


def delete(args: argparse.Namespace) -> None:
    validate_stack_name(args.stack)
    validate_region(args.region)
    stack = existing_stack(args)
    if stack is None:
        print(f"{args.stack} is absent in {args.region}.")
        return
    stack_id = stack["StackId"]
    aws(args.region, "cloudformation", "delete-stack", "--stack-name", stack_id)
    aws(args.region, "cloudformation", "wait", "stack-delete-complete", "--stack-name", stack_id)
    print(f"Removed {args.stack} from {args.region}.")


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="operation", required=True)
    commands.add_parser("package").add_argument("--output", type=Path, required=True)
    commands.add_parser("smoke").add_argument("--template", type=Path, required=True)
    for operation in ("deploy", "verify", "delete"):
        sub = commands.add_parser(operation)
        sub.add_argument("--stack", default="ai-review-bench")
        sub.add_argument("--region", required=True)
        if operation == "deploy":
            sub.add_argument("--role-arn", required=True)
    args = cli.parse_args()
    if hasattr(args, "stack"):
        try:
            validate_stack_name(args.stack)
        except ValueError as error:
            cli.error(str(error))
    if hasattr(args, "region"):
        try:
            validate_region(args.region)
        except ValueError as error:
            cli.error(str(error))
    if args.operation == "deploy":
        try:
            validate_role_arn(args.role_arn)
        except ValueError as error:
            cli.error(str(error))
    if args.operation == "delete":
        delete(args)
        return
    commit = revision()
    if args.operation == "package":
        args.output.write_text(package(commit), encoding="utf-8")
    elif args.operation == "smoke":
        smoke(args.template, commit)
    elif args.operation == "deploy":
        deploy(args, commit)
    else:
        verify(args, commit)


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as error:
        sys.exit(error.stderr or str(error))
    except (ValueError, OSError) as error:
        sys.exit(str(error))
