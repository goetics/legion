"""Exercise the worktree guard against real disposable Git repositories."""

import json
import subprocess
from pathlib import Path

import pytest

from legion.cli.main import main
from legion.domain.errors import InvalidInputError, WorktreePolicyError
from legion.worktree import check_worktree, create_worktree_job, extract_patch
from legion.worktree.policy import read_policy


def _git(root: Path, *args: str) -> bytes:
    return subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True).stdout


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    root.mkdir()
    _git(root, "init", "-q")
    _git(root, "config", "user.name", "Test")
    _git(root, "config", "user.email", "test@example.invalid")
    _git(root, "config", "commit.gpgsign", "false")
    (root / "tests").mkdir()
    (root / "tests/test_locked.py").write_text("assert True\n")
    (root / "owned.py").write_text("value = 1\n")
    (root / "other.py").write_text("other = 1\n")
    (root / "Makefile").write_text("check:\n\tpytest\n")
    (root / ".gitignore").write_text(".pytest_cache/\n__pycache__/\n")
    _git(root, "add", ".")
    _git(root, "commit", "-qm", "base")
    return root


def _job(repo: Path, *owned: str) -> Path:
    job, _ = create_worktree_job(
        repo, repo.parent / "state", owned or ("owned.py",), ("tests/test_locked.py",)
    )
    return job


def _reject(job: Path, code: str) -> None:
    result = check_worktree(job)
    assert not result.ok
    assert code in {violation.code for violation in result.violations}
    with pytest.raises(WorktreePolicyError) as exc:
        extract_patch(job)
    assert exc.value.exit_code == 1
    assert (job / "wt").is_dir()


def test_cli_valid_edit_and_ignored_caches(repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert (
        main(
            [
                "worktree",
                "create",
                "--repo-root",
                str(repo),
                "--state-dir",
                str(repo.parent / "state"),
                "--owned-path",
                "owned.py",
                "--locked-test-path",
                "tests/test_locked.py",
                "--strict-ignored",
                "--json",
            ]
        )
        == 0
    )
    created = json.loads(capsys.readouterr().out)
    job = Path(created["job_dir"])
    wt = Path(created["worktree_path"])
    assert wt == job / "wt"
    assert read_policy(job / "meta/policy.json").owned_paths == ("owned.py",)
    assert not _git(wt, "branch", "--show-current")
    (wt / "owned.py").write_text("value = 2\n")
    for cache in (".pytest_cache", "__pycache__"):
        (wt / cache).mkdir()
        (wt / cache / "benign").write_bytes(b"cache")
    args = ["--job-dir", str(job), "--json"]
    assert main(["worktree", "check", *args]) == 0
    checked = json.loads(capsys.readouterr().out)
    assert checked["ok"]
    assert checked["touched_paths"] == ["owned.py"]
    assert main(["worktree", "patch", *args]) == 0
    patch = Path(json.loads(capsys.readouterr().out)["patch_path"])
    assert patch.parent == job / "patches"
    assert not _git(repo, "status", "--porcelain")
    _git(repo, "apply", str(patch))
    assert (repo / "owned.py").read_text() == "value = 2\n"
    assert main(["worktree", "clean", *args]) == 0
    assert json.loads(capsys.readouterr().out)["ok"]
    assert not wt.exists()
    assert patch.exists()


def test_mixed_edit_preserves_worker_and_destination(repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    job = _job(repo)
    wt = job / "wt"
    (wt / "owned.py").write_text("value = 2\n")
    _git(wt, "add", "owned.py")
    (wt / "other.py").unlink()
    args = ["--job-dir", str(job), "--json"]
    assert main(["worktree", "check", *args]) == 1
    checked = json.loads(capsys.readouterr().out)
    assert checked["touched_paths"] == ["other.py", "owned.py"]
    assert main(["worktree", "patch", *args]) == 1
    error = json.loads(capsys.readouterr().out)["error"]
    assert error["code"] == "WORKTREE_POLICY_VIOLATION"
    assert error["exit_code"] == 1
    assert error["details"]["violations"][0]["code"] == "OUT_OF_SCOPE"
    assert error["details"]["warnings"] == []
    assert not _git(repo, "status", "--porcelain")
    assert (wt / "owned.py").read_text() == "value = 2\n"
    assert not (wt / "other.py").exists()
    assert not (job / "patches").exists()


def test_locked_test(repo: Path) -> None:
    job = _job(repo)
    (job / "wt/tests/test_locked.py").write_text("assert False\n")
    _reject(job, "LOCKED_TEST_MODIFIED")


@pytest.mark.parametrize("owned", ["owned.py", "renamed.py"])
def test_cross_boundary_rename(repo: Path, owned: str) -> None:
    job = _job(repo, owned)
    _git(job / "wt", "mv", "owned.py", "renamed.py")
    assert check_worktree(job).touched_paths == ("owned.py", "renamed.py")
    _reject(job, "OUT_OF_SCOPE_RENAME")


@pytest.mark.parametrize(
    "name", ["conftest.py", "tests/conftest.py", ".gitattributes", ".github/workflows/ci.yml"]
)
def test_untracked_protected_path(repo: Path, name: str) -> None:
    job = _job(repo)
    file = job / "wt" / name
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text("changed\n")
    _reject(job, "PROTECTED_PATH")


def test_gate_requires_explicit_ownership(repo: Path) -> None:
    job = _job(repo)
    (job / "wt/Makefile").write_text("check:\n\ttrue\n")
    _reject(job, "PROTECTED_PATH")
    allowed = _job(repo, "Makefile")
    (allowed / "wt/Makefile").write_text("check:\n\tpytest -rs\n")
    assert check_worktree(allowed).ok


def test_worker_head_moved(repo: Path) -> None:
    job = _job(repo)
    wt = job / "wt"
    (wt / "owned.py").write_text("value = 2\n")
    _git(wt, "commit", "-qam", "worker change")
    _reject(job, "WORKER_HEAD_MOVED")


def test_destination_head_moved(repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    job = _job(repo)
    (job / "wt/owned.py").write_text("value = 2\n")
    (repo / "other.py").write_text("other = 2\n")
    _git(repo, "commit", "-qam", "disjoint change")
    with pytest.raises(WorktreePolicyError, match="policy violation") as exc:
        extract_patch(job)
    assert exc.value.details["violations"][0]["code"] == "DEST_HEAD_MOVED"
    args = ["worktree", "patch", "--job-dir", str(job), "--allow-advanced-head", "--json"]
    assert main(args) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["dest_head"] != result["base_head"]
    _git(repo, "apply", "--check", result["patch_path"])
    (repo / "owned.py").write_text("value = 3\n")
    with pytest.raises(WorktreePolicyError) as overlap:
        extract_patch(job, allow_advanced_head=True)
    assert overlap.value.details["violations"][0]["code"] == "DEST_OVERLAP"
    _git(repo, "commit", "-qam", "conflicting change")
    assert main(args) == 1
    error = json.loads(capsys.readouterr().out)["error"]
    assert error["details"]["violations"][0]["code"] == "PATCH_APPLY_CHECK_FAILED"
    assert (repo / "owned.py").read_text() == "value = 3\n"


@pytest.mark.parametrize("kind", ["symlink", "nested", "gitlink"])
def test_disallowed_mode(repo: Path, kind: str) -> None:
    job = _job(repo, "escape")
    wt = job / "wt"
    target = wt / "escape"
    if kind == "symlink":
        target.symlink_to(repo / "other.py")
    elif kind == "nested":
        target.mkdir()
        _git(target, "init", "-q")
    else:
        head = _git(wt, "rev-parse", "HEAD").decode().strip()
        _git(wt, "update-index", "--add", "--cacheinfo", f"160000,{head},escape")
    _reject(job, "DISALLOWED_MODE")


def test_external_parent_even_with_symlinks_allowed(repo: Path) -> None:
    job, _ = create_worktree_job(
        repo, repo.parent / "state", ("tests", "tests/test_locked.py"), allow_symlinks=True
    )
    tests = job / "wt/tests"
    (tests / "test_locked.py").unlink()
    tests.rmdir()
    tests.symlink_to(repo / "tests", target_is_directory=True)
    _reject(job, "OUT_OF_SCOPE")
    assert (repo / "tests/test_locked.py").read_text() == "assert True\n"


@pytest.mark.parametrize("text", ["@pytest.mark.skip\n", "PYTEST_CURRENT_TEST\n"])
def test_hard_skip_ratchet(repo: Path, text: str) -> None:
    job = _job(repo)
    (job / "wt/owned.py").write_text(text)
    _reject(job, "SUPPRESSION_OR_SKIP_ADDED")
    assert check_worktree(job, allow_skip_delta=True).ok


@pytest.mark.parametrize("strict", [False, True])
def test_suppression_ratchet(repo: Path, *, strict: bool) -> None:
    job, _ = create_worktree_job(repo, repo.parent / "state", ("owned.py",), strict_suppressions=strict)
    (job / "wt/owned.py").write_text("value = 2  # noqa\n")
    if strict:
        _reject(job, "SUPPRESSION_OR_SKIP_ADDED")
        assert check_worktree(job, allow_suppression_delta=True).ok
    else:
        result = extract_patch(job)
        assert any("# noqa" in warning for warning in result.warnings)


def test_worker_failed(repo: Path) -> None:
    job = _job(repo)
    (job / "wt/owned.py").write_text("value = 2\n")
    result = check_worktree(job, worker_exit_code=1)
    assert not result.ok
    assert result.violations[0].code == "WORKER_NONZERO_EXIT"
    with pytest.raises(WorktreePolicyError) as exc:
        extract_patch(job, worker_exit_code=1)
    assert exc.value.exit_code == 1
    assert exc.value.details["violations"][0]["code"] == "WORKER_NONZERO_EXIT"
    assert (job / "wt").exists()


def test_strict_ignored_directory(repo: Path) -> None:
    job, _ = create_worktree_job(repo, repo.parent / "state", ("owned.py",), strict_ignored=True)
    cache = job / "wt/.pytest_cache"
    cache.mkdir()
    (cache / "inject.pth").write_text("import injected\n")
    _reject(job, "PROTECTED_IGNORED_FILE")


def test_invalid_scope_and_job_location(repo: Path) -> None:
    for path in ("", "/absolute", "../other.py", "tests/./test_locked.py", ".git/config"):
        with pytest.raises(InvalidInputError):
            _job(repo, path)
    with pytest.raises(InvalidInputError):
        _job(repo, "tests\\test_locked.py")
    with pytest.raises(InvalidInputError):
        create_worktree_job(repo, repo / "state", ("owned.py",))
    with pytest.raises(InvalidInputError):
        create_worktree_job(repo, repo.parent / "state", ("owned.py",), job_id="../outside")
