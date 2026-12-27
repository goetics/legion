"""Immutable worktree job metadata and guard results."""

import json
from dataclasses import asdict, dataclass
from pathlib import Path, PureWindowsPath
from tempfile import NamedTemporaryFile

from legion.domain.errors import InvalidInputError

DEFAULT_PROTECTED_GLOBS = (
    ".gitignore",
    ".gitattributes",
    ".gitmodules",
    "Makefile",
    "pyproject.toml",
    "setup.cfg",
    "setup.py",
    "uv.lock",
    "package.json",
    "Cargo.toml",
    "go.mod",
    "conftest.py",
    "**/conftest.py",
    "pytest.ini",
    "tox.ini",
    ".ruff.toml",
    "ruff.toml",
    "mypy.ini",
    ".golangci.yml",
    ".golangci.yaml",
    ".github/**",
)


def validate_repo_rel_path(path: str) -> str:
    normalized = path.replace("\\", "/")
    parts = normalized.split("/")
    if (
        not normalized
        or normalized.startswith("/")
        or PureWindowsPath(normalized).drive
        or "\0" in normalized
        or any(part.lower() in {".", "..", ".git"} for part in parts)
    ):
        raise InvalidInputError(f"Invalid repository-relative path: {path!r}")
    return "/".join(part for part in parts if part)


@dataclass(frozen=True)
class WorktreePolicy:
    schema_version: int
    job_id: str
    repo_root: str
    git_common_dir: str
    worktree_path: str
    base_head: str
    owned_paths: tuple[str, ...]
    locked_test_paths: tuple[str, ...]
    protected_globs: tuple[str, ...]
    created_utc: str
    allow_symlinks: bool = False
    allow_submodules: bool = False
    strict_ignored: bool = False
    strict_suppressions: bool = False


@dataclass(frozen=True)
class WorktreeViolation:
    code: str
    path: str | None
    message: str


@dataclass(frozen=True)
class WorktreeCheckResult:
    ok: bool
    base_head: str
    worker_head: str
    touched_paths: tuple[str, ...]
    violations: tuple[WorktreeViolation, ...]
    warnings: tuple[str, ...]


@dataclass(frozen=True)
class WorktreePatchResult:
    patch_path: str
    touched_paths: tuple[str, ...]
    warnings: tuple[str, ...]
    base_head: str
    dest_head: str


def write_policy(policy: WorktreePolicy, path: Path) -> None:
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    path.parent.chmod(0o700)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
        try:
            json.dump(asdict(policy), stream, indent=2, sort_keys=True)
            stream.close()
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


def read_policy(path: Path) -> WorktreePolicy:
    error = f"Invalid worktree policy: {path}"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or data.get("schema_version") != 1:
            raise InvalidInputError(error)
        for key in ("owned_paths", "locked_test_paths", "protected_globs"):
            values = data[key]
            if not isinstance(values, list) or not all(isinstance(value, str) for value in values):
                raise InvalidInputError(error)
            data[key] = tuple(values)
        policy = WorktreePolicy(**data)
        if not all(
            isinstance(value, str) and value
            for value in (
                policy.job_id,
                policy.repo_root,
                policy.git_common_dir,
                policy.worktree_path,
                policy.base_head,
                policy.created_utc,
            )
        ) or not all(
            isinstance(flag, bool)
            for flag in (
                policy.allow_symlinks,
                policy.allow_submodules,
                policy.strict_ignored,
                policy.strict_suppressions,
            )
        ):
            raise InvalidInputError(error)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise InvalidInputError(error) from exc
    return policy
