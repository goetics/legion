"""Guard a detached Git worktree and export its changes for review."""

import os
import stat
import subprocess
import uuid
from collections.abc import Iterator, Sequence
from dataclasses import asdict
from datetime import UTC, datetime
from fnmatch import fnmatchcase
from pathlib import Path
from tempfile import TemporaryDirectory

from legion.domain.errors import InvalidInputError, WorktreePolicyError
from legion.worktree.policy import (
    DEFAULT_PROTECTED_GLOBS,
    WorktreeCheckResult,
    WorktreePatchResult,
    WorktreePolicy,
    WorktreeViolation,
    read_policy,
    validate_repo_rel_path,
    write_policy,
)

_HARD_PATTERNS = (
    b"@pytest.mark.skip",
    b"@pytest.mark.skipif",
    b"pytest.skip(",
    b"#[ignore",
    b"t.Skip(",
    b"PYTEST_CURRENT_TEST",
    b'"pytest" in sys.modules',
    b"'pytest' in sys.modules",
)
_ADVISORY_PATTERNS = (b"# noqa", b"# type: ignore", b"# pragma: no cover", b"//nolint", b"#[allow(")


def _git(root: Path, *args: str, index: Path | None = None) -> bytes:
    for key in ("GIT_DIR", "GIT_INDEX_FILE", "GIT_WORK_TREE", "GIT_COMMON_DIR"):
        if key in os.environ:
            raise InvalidInputError(f"Unset {key} before using the worktree guard")
    env = {**os.environ, "GIT_LITERAL_PATHSPECS": "1"}
    if index is not None:
        env["GIT_INDEX_FILE"] = str(index)
    try:
        result = subprocess.run(["git", "-C", str(root), *args], env=env, capture_output=True, check=False)
    except OSError as exc:
        raise InvalidInputError(f"Cannot run git: {exc}") from exc
    if result.returncode:
        raise InvalidInputError(os.fsdecode(result.stderr).strip() or f"git {args[0]} failed")
    return result.stdout


def _revision(root: Path, *args: str) -> str:
    return os.fsdecode(_git(root, "rev-parse", *args).removesuffix(b"\n"))


def _common_dir(root: Path) -> str:
    return _revision(root, "--path-format=absolute", "--git-common-dir")


def _head(root: Path) -> str:
    return _revision(root, "--verify", "HEAD")


def create_worktree_job(
    repo_root: Path,
    state_dir: Path,
    owned_paths: Sequence[str],
    locked_test_paths: Sequence[str] = (),
    *,
    allow_symlinks: bool = False,
    allow_submodules: bool = False,
    strict_ignored: bool = False,
    strict_suppressions: bool = False,
    job_id: str | None = None,
) -> tuple[Path, WorktreePolicy]:
    root = Path(_revision(repo_root, "--show-toplevel")).resolve()
    common_dir = _common_dir(root)
    base = _head(root)
    owned = tuple(validate_repo_rel_path(path) for path in owned_paths)
    locked = tuple(validate_repo_rel_path(path) for path in locked_test_paths)
    if not owned:
        raise InvalidInputError("At least one owned path is required")
    if set(owned).intersection(locked):
        raise InvalidInputError("Owned and locked test paths overlap")
    if job_id is None:
        job_id = uuid.uuid4().hex
    if validate_repo_rel_path(job_id) != job_id or "/" in job_id:
        raise InvalidInputError("Job ID must be a single directory name")
    job_dir = (state_dir / "worktree_jobs" / job_id).resolve()
    if job_dir.is_relative_to(root):
        raise InvalidInputError("Worktree job must be outside the repository")
    try:
        job_dir.mkdir(mode=0o700, parents=True)
    except OSError as exc:
        raise InvalidInputError(f"Cannot create worktree job: {exc}") from exc
    wt = job_dir / "wt"
    _git(root, "worktree", "add", "--detach", str(wt), base)
    policy = WorktreePolicy(
        schema_version=1,
        job_id=job_id,
        repo_root=str(root),
        git_common_dir=common_dir,
        worktree_path=str(wt),
        base_head=base,
        owned_paths=owned,
        locked_test_paths=locked,
        protected_globs=DEFAULT_PROTECTED_GLOBS,
        allow_symlinks=allow_symlinks,
        allow_submodules=allow_submodules,
        strict_ignored=strict_ignored,
        strict_suppressions=strict_suppressions,
        created_utc=datetime.now(UTC).isoformat().replace("+00:00", "Z"),
    )
    write_policy(policy, job_dir / "meta" / "policy.json")
    return job_dir, policy


def _load_job(job_dir: Path) -> WorktreePolicy:
    policy = read_policy(job_dir / "meta" / "policy.json")
    wt = job_dir.resolve() / "wt"
    if (
        not wt.is_dir()
        or wt.is_symlink()
        or str(wt) != policy.worktree_path
        or _revision(wt, "--show-toplevel") != str(wt)
        or _common_dir(wt) != policy.git_common_dir
    ):
        raise InvalidInputError("Worktree does not match the job policy")
    return policy


def _fields(data: bytes) -> Iterator[bytes]:
    return iter(data.removesuffix(b"\0").split(b"\0") if data else ())


def _status(wt: Path, *options: str) -> Iterator[tuple[bytes, str]]:
    fields = _fields(_git(wt, "status", "--porcelain=v1", "-z", *options))
    for entry in fields:
        code = entry[:2]
        yield code, os.fsdecode(entry[3:])
        if b"R" in code or b"C" in code:
            yield code, os.fsdecode(next(fields))


def _inventory(wt: Path, base: str) -> tuple[dict[str, set[bytes]], set[str]]:
    modes: dict[str, set[bytes]] = {}
    renames: set[str] = set()
    for code, path in _status(wt, "-uall", "--ignore-submodules=none"):
        modes.setdefault(path, set())
        if b"R" in code:
            renames.add(path)
    # A staged gitlink or symlink can disappear from the worktree before inspection.
    for options in ((), ("--cached",)):
        raw = _fields(
            _git(wt, "diff", "--raw", "-z", "--no-renames", "--ignore-submodules=none", *options, base)
        )
        for header in raw:
            path = os.fsdecode(next(raw))
            old, new = header[1:].split()[:2]
            modes.setdefault(path, set()).update((old, new))
    names = _fields(_git(wt, "diff", "--name-status", "-z", "-M", base))
    for code in names:
        path = os.fsdecode(next(names))
        modes.setdefault(path, set())
        if code.startswith((b"R", b"C")):
            other = os.fsdecode(next(names))
            modes.setdefault(other, set())
            if code.startswith(b"R"):
                renames.update((path, other))
    return modes, renames


def _ignored_violations(wt: Path) -> Iterator[WorktreeViolation]:
    for code, path in _status(wt, "--ignored=matching"):
        if code != b"!!":
            continue
        # Git reports a whole ignored directory when the directory itself matches.
        target = wt / path
        files = (
            (directory / name for directory, _, names in target.walk() for name in names)
            if path.endswith("/")
            else (target,)
        )
        for file in files:
            if file.name in {"conftest.py", "pytest.ini", "sitecustomize.py"} or file.name.endswith(".pth"):
                yield WorktreeViolation(
                    "PROTECTED_IGNORED_FILE", file.relative_to(wt).as_posix(), "Ignored test environment file"
                )


def _protected(path: str, globs: tuple[str, ...]) -> bool:
    name = Path(path).name
    return any(fnmatchcase(path, pattern) or fnmatchcase(name, pattern) for pattern in globs)


def _path_violations(
    policy: WorktreePolicy, path: str, modes: set[bytes], renames: set[str]
) -> Iterator[WorktreeViolation]:
    wt = Path(policy.worktree_path)
    target = wt / path
    try:
        inside = target.parent.resolve().is_relative_to(wt)
    except (OSError, RuntimeError):
        inside = False
    if not inside:
        yield WorktreeViolation("OUT_OF_SCOPE", path, "Cannot resolve parent within the worktree")
        return
    try:
        mode = os.lstat(target).st_mode
    except (FileNotFoundError, NotADirectoryError):
        pass
    else:
        if stat.S_ISLNK(mode):
            modes.add(b"120000")
        elif stat.S_ISDIR(mode) and (target / ".git").exists():
            modes.add(b"160000")
    if (b"120000" in modes and not policy.allow_symlinks) or (
        b"160000" in modes and not policy.allow_submodules
    ):
        yield WorktreeViolation("DISALLOWED_MODE", path, "Symlink or submodule is disallowed")
    if path in policy.locked_test_paths:
        yield WorktreeViolation("LOCKED_TEST_MODIFIED", path, "Locked test was modified")
    if path not in policy.owned_paths:
        if _protected(path, policy.protected_globs):
            yield WorktreeViolation("PROTECTED_PATH", path, "Protected path requires explicit ownership")
        code = "OUT_OF_SCOPE_RENAME" if path in renames else "OUT_OF_SCOPE"
        yield WorktreeViolation(code, path, "Path is outside the owned scope")


def _ratchet(
    diff: bytes,
    violations: list[WorktreeViolation],
    warnings: list[str],
    *,
    allow_skip_delta: bool,
    strict_suppressions: bool,
) -> None:
    for line in diff.split(b"\n"):
        if not line.startswith(b"+") or line.startswith(b"+++ "):
            continue
        for pattern in _HARD_PATTERNS + _ADVISORY_PATTERNS:
            if pattern not in line or (pattern == b"@pytest.mark.skip" and b"@pytest.mark.skipif" in line):
                continue
            message = f"Added {pattern.decode()}"
            if pattern in _HARD_PATTERNS:
                if not allow_skip_delta:
                    violations.append(WorktreeViolation("SUPPRESSION_OR_SKIP_ADDED", None, message))
            elif strict_suppressions:
                violations.append(WorktreeViolation("SUPPRESSION_OR_SKIP_ADDED", None, message))
            else:
                warnings.append(message)


def _check(
    policy: WorktreePolicy,
    index: Path,
    worker_exit_code: int | None,
    *,
    allow_skip_delta: bool,
    allow_suppression_delta: bool,
) -> WorktreeCheckResult:
    wt = Path(policy.worktree_path)
    base = policy.base_head
    worker_head = _head(wt)
    violations: list[WorktreeViolation] = []
    warnings: list[str] = []
    if worker_exit_code is not None and worker_exit_code != 0:
        violations.append(
            WorktreeViolation("WORKER_NONZERO_EXIT", None, f"Worker exited with {worker_exit_code}")
        )
    if worker_head != base:
        violations.append(WorktreeViolation("WORKER_HEAD_MOVED", None, "Worker HEAD differs from the base"))
    modes, renames = _inventory(wt, base)
    touched = tuple(sorted(modes))
    for path in touched:
        violations.extend(_path_violations(policy, path, modes[path], renames))
    if policy.strict_ignored:
        violations.extend(sorted(_ignored_violations(wt), key=lambda violation: violation.path or ""))
    if touched and not violations:
        _git(wt, "read-tree", base, index=index)
        # A staged addition can have been deleted again before the worker stopped.
        tracked = set(_fields(_git(wt, "ls-files", "-z", "--", *touched, index=index)))
        paths = [path for path in touched if os.fsencode(path) in tracked or os.path.lexists(wt / path)]
        if paths:
            _git(wt, "add", "-A", "-f", "--", *paths, index=index)
        diff = _git(
            wt,
            "diff",
            "--cached",
            "--unified=0",
            "--no-color",
            "--no-ext-diff",
            "--no-textconv",
            base,
            index=index,
        )
        _ratchet(
            diff,
            violations,
            warnings,
            allow_skip_delta=allow_skip_delta,
            strict_suppressions=policy.strict_suppressions and not allow_suppression_delta,
        )
    return WorktreeCheckResult(not violations, base, worker_head, touched, tuple(violations), tuple(warnings))


def _recorded_exit_code(job_dir: Path, explicit: int | None) -> int | None:
    if explicit is not None:
        return explicit
    exit_file = job_dir.resolve() / "meta" / "exit"
    if not exit_file.exists():
        return None
    try:
        return int(exit_file.read_text(encoding="utf-8").strip())
    except (OSError, ValueError) as exc:
        raise InvalidInputError(f"Invalid recorded worker exit code: {exit_file}") from exc


def check_worktree(
    job_dir: Path,
    *,
    worker_exit_code: int | None = None,
    allow_skip_delta: bool = False,
    allow_suppression_delta: bool = False,
) -> WorktreeCheckResult:
    policy = _load_job(job_dir)
    effective_exit = _recorded_exit_code(job_dir, worker_exit_code)
    with TemporaryDirectory() as temp:
        return _check(
            policy,
            Path(temp) / "index",
            effective_exit,
            allow_skip_delta=allow_skip_delta,
            allow_suppression_delta=allow_suppression_delta,
        )


def _policy_error(violations: Sequence[WorktreeViolation], warnings: tuple[str, ...]) -> WorktreePolicyError:
    return WorktreePolicyError(
        "Worktree policy violation",
        details={"violations": [asdict(item) for item in violations], "warnings": list(warnings)},
    )


def extract_patch(
    job_dir: Path,
    *,
    worker_exit_code: int | None = None,
    allow_advanced_head: bool = False,
    allow_skip_delta: bool = False,
    allow_suppression_delta: bool = False,
) -> WorktreePatchResult:
    policy = _load_job(job_dir)
    effective_exit = _recorded_exit_code(job_dir, worker_exit_code)
    root = Path(policy.repo_root)
    with TemporaryDirectory() as temp:
        # Export the same index snapshot that passed the added-line checks.
        index = Path(temp) / "index"
        result = _check(
            policy,
            index,
            effective_exit,
            allow_skip_delta=allow_skip_delta,
            allow_suppression_delta=allow_suppression_delta,
        )
        if not result.ok:
            raise _policy_error(result.violations, result.warnings)
        if not result.touched_paths:
            raise InvalidInputError("No changes in worktree")
        dest_head = _head(root)
        if dest_head != policy.base_head and not allow_advanced_head:
            raise _policy_error(
                [WorktreeViolation("DEST_HEAD_MOVED", None, "Destination HEAD differs from the base")],
                result.warnings,
            )
        if _git(root, "status", "--porcelain", "-uall", "--ignored", "--", *result.touched_paths):
            raise _policy_error(
                [WorktreeViolation("DEST_OVERLAP", None, "Destination has changes to touched paths")],
                result.warnings,
            )
        patch = _git(
            Path(policy.worktree_path),
            "diff",
            "--cached",
            "--binary",
            "--full-index",
            "--no-color",
            "--no-ext-diff",
            "--no-textconv",
            "--src-prefix=a/",
            "--dst-prefix=b/",
            policy.base_head,
            index=index,
        )
    if not patch:
        raise InvalidInputError("No changes in worktree")
    directory = job_dir.resolve() / "patches"
    directory.mkdir(mode=0o700, exist_ok=True)
    path = directory / f"review-{uuid.uuid4().hex[:8]}.patch"
    with path.open("xb") as stream:
        stream.write(patch)
    try:
        _git(root, "apply", "--check", str(path))
    except InvalidInputError as exc:
        raise _policy_error(
            [WorktreeViolation("PATCH_APPLY_CHECK_FAILED", None, str(exc))], result.warnings
        ) from exc
    return WorktreePatchResult(str(path), result.touched_paths, result.warnings, policy.base_head, dest_head)


def clean_worktree(job_dir: Path) -> None:
    policy = _load_job(job_dir)
    root = Path(policy.repo_root)
    entries = _fields(_git(root, "worktree", "list", "--porcelain", "-z"))
    if os.fsencode(f"worktree {policy.worktree_path}") not in entries:
        raise InvalidInputError("Worktree is not registered in the repository")
    _git(root, "worktree", "remove", "--force", policy.worktree_path)
