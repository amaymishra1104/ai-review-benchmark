"""Read-only loader for the repository's benchmark case fixtures."""

from dataclasses import dataclass
from pathlib import Path

from benchmark.errors import NotFoundError, ValidationError
from benchmark.fingerprint import canonical_json, sha256_hex


DEFAULT_CASES_DIR = Path(__file__).resolve().parents[1] / "cases"


@dataclass(frozen=True)
class LoadedCaseFixture:
    """Read-only representation of a single case directory under cases/."""

    case_id: str
    title: str
    body: str
    patch: str
    evidence: str | None
    content_fingerprint: str

    @property
    def has_evidence(self) -> bool:
        return self.evidence is not None

    def to_metadata(self) -> dict[str, object]:
        """Build non-conflicting metadata matching the on-disk case files."""
        return {
            "source_dir": f"cases/{self.case_id}",
            "body": self.body,
            "has_evidence": self.has_evidence,
            "evidence_file": "evidence.md" if self.has_evidence else None,
            "patch_bytes": len(self.patch.encode("utf-8")),
        }


def load_case_fixture(case_id: str, cases_dir: Path | None = None) -> LoadedCaseFixture:
    """Load one case directory read-only and compute its content fingerprint."""
    root = cases_dir or DEFAULT_CASES_DIR
    if not case_id or "/" in case_id or "\\" in case_id or case_id in {".", ".."}:
        raise ValidationError(f"Invalid case identifier: {case_id!r}.")
    case_dir = root / case_id
    if not case_dir.is_dir():
        raise NotFoundError(f"Case directory not found: {case_dir}")

    title_path = case_dir / "title.txt"
    body_path = case_dir / "body.md"
    patch_path = case_dir / "change.patch"
    evidence_path = case_dir / "evidence.md"

    for required in (title_path, body_path, patch_path):
        if not required.is_file():
            raise ValidationError(f"Case {case_id!r} is missing required file {required.name}.")

    title = title_path.read_text(encoding="utf-8").strip()
    if not title:
        raise ValidationError(f"Case {case_id!r} has an empty title.txt.")
    body = body_path.read_text(encoding="utf-8").strip()
    patch = patch_path.read_text(encoding="utf-8")
    evidence = evidence_path.read_text(encoding="utf-8") if evidence_path.is_file() else None

    fingerprint = sha256_hex(
        canonical_json(
            {
                "schema": "case-fixture-v1",
                "case_id": case_id,
                "title": title,
                "body": body,
                "patch": patch,
                "evidence": evidence,
            }
        )
    )
    return LoadedCaseFixture(
        case_id=case_id,
        title=title,
        body=body,
        patch=patch,
        evidence=evidence,
        content_fingerprint=fingerprint,
    )


def discover_case_fixtures(cases_dir: Path | None = None) -> list[LoadedCaseFixture]:
    """Discover and load all numeric case directories under ``cases_dir`` sorted by ID."""
    root = cases_dir or DEFAULT_CASES_DIR
    if not root.is_dir():
        raise NotFoundError(f"Cases directory not found: {root}")
    case_dirs = sorted(
        (entry for entry in root.iterdir() if entry.is_dir() and entry.name.isdigit()),
        key=lambda p: (int(p.name), p.name),
    )
    return [load_case_fixture(entry.name, cases_dir=root) for entry in case_dirs]
