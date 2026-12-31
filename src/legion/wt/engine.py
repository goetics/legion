"""Cross-platform parallel Git worktree isolation engine (stdlib-only)."""

from __future__ import annotations

import contextlib
import functools
import hashlib
import os
import re
import shutil
import signal
import sqlite3
import subprocess
import sys
import tempfile
import time
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from legion.domain.errors import InvalidInputError, WorktreePolicyError
from legion.domain.models import SCHEMA_VERSION, format_utc
from legion.state.store import CoordStore
from legion.telemetry.logger import TelemetryLogger

DEFAULT_ALLOWLIST: tuple[str, ...] = (".env", ".env.local")
_FORBIDDEN_ALLOWLIST_PARTS: frozenset[str] = frozenset({".venv", ".git", "__pycache__"})
_DB_SUFFIXES: frozenset[str] = frozenset({".db", ".sqlite", ".sqlite3", ".duckdb"})
_SQLITE_SUFFIXES: frozenset[str] = frozenset({".db", ".sqlite", ".sqlite3"})
_STAMP_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_WT_ENV_FILENAME = ".wt-env"
_PORT_BASE = 20_000
_PORT_SPAN = 40_000


@dataclass(frozen=True)
class CowProbeResult:
    directory: str
    fs_dev: int
    mechanism: str
    cow_supported: bool
    uv_cache_dir: str
    uv_cache_dev: int | None
    uv_cache_same_mount: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "directory": self.directory,
            "fs_dev": self.fs_dev,
            "mechanism": self.mechanism,
            "cow_supported": self.cow_supported,
            "uv_cache_dir": self.uv_cache_dir,
            "uv_cache_dev": self.uv_cache_dev,
            "uv_cache_same_mount": self.uv_cache_same_mount,
        }


@dataclass(frozen=True)
class WtCreateResult:
    stamp: str
    repo: str
    wt_dir: str
    branch: str
    port: int
    lease_id: str | None
    cow_supported: bool
    uv_cache_remapped: bool
    uv_cache_dir: str | None
    copied_files: tuple[str, ...]
    warnings: tuple[str, ...]
    duration_ms: float
    scratch_dir: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "stamp": self.stamp,
            "repo": self.repo,
            "wt_dir": self.wt_dir,
            "branch": self.branch,
            "port": self.port,
            "lease_id": self.lease_id,
            "cow_supported": self.cow_supported,
            "uv_cache_remapped": self.uv_cache_remapped,
            "uv_cache_dir": self.uv_cache_dir,
            "scratch_dir": self.scratch_dir,
            "copied_files": list(self.copied_files),
            "warnings": list(self.warnings),
            "duration_ms": self.duration_ms,
        }


@dataclass(frozen=True)
class WtTeardownResult:
    stamp: str
    repo: str
    wt_dir: str
    branch: str | None
    lease_id: str | None
    backup_ref: str | None
    reaped_pids: tuple[int, ...]
    branch_deleted: bool
    duration_ms: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "stamp": self.stamp,
            "repo": self.repo,
            "wt_dir": self.wt_dir,
            "branch": self.branch,
            "lease_id": self.lease_id,
            "backup_ref": self.backup_ref,
            "reaped_pids": list(self.reaped_pids),
            "branch_deleted": self.branch_deleted,
            "duration_ms": self.duration_ms,
        }


@dataclass(frozen=True)
class WtEntry:
    path: str
    head: str | None
    branch: str | None
    locked: bool
    dirty: bool
    lease_id: str | None
    lease_state: str | None
    worktree_state: str | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "head": self.head,
            "branch": self.branch,
            "locked": self.locked,
            "dirty": self.dirty,
            "lease_id": self.lease_id,
            "lease_state": self.lease_state,
            "worktree_state": self.worktree_state,
        }


@dataclass(frozen=True)
class WtListResult:
    repo: str
    worktrees: tuple[WtEntry, ...]
    backup_refs: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "repo": self.repo,
            "worktrees": [w.to_dict() for w in self.worktrees],
            "backup_refs": list(self.backup_refs),
        }


def compute_wt_port(stamp: str) -> int:
    digest = hashlib.sha256(stamp.encode("utf-8")).digest()
    return _PORT_BASE + (int.from_bytes(digest[:4], "big") % _PORT_SPAN)


def _generate_stamp() -> str:
    now = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    return f"{now}-{uuid.uuid4().hex[:6]}"


def _validate_stamp(stamp: str) -> str:
    cleaned = stamp.strip()
    if not cleaned or not _STAMP_RE.match(cleaned) or ".." in cleaned:
        raise InvalidInputError(f"Invalid worktree stamp: {stamp!r}")
    return cleaned


def _clean_git_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in {"GIT_DIR", "GIT_INDEX_FILE", "GIT_WORK_TREE", "GIT_COMMON_DIR", "GIT_LITERAL_PATHSPECS"}
    }
    if extra:
        env.update(extra)
    return env


def _git_run(
    cwd: Path,
    *args: str,
    env_extra: dict[str, str] | None = None,
    input_bytes: bytes | None = None,
    check: bool = True,
) -> subprocess.CompletedProcess[bytes]:
    try:
        proc = subprocess.run(
            ["git", "-C", str(cwd), *args],
            env=_clean_git_env(env_extra),
            input=input_bytes,
            capture_output=True,
            check=False,
        )
    except OSError as exc:
        raise InvalidInputError(f"Failed executing git: {exc}") from exc
    if check and proc.returncode != 0:
        msg = os.fsdecode(proc.stderr).strip() or os.fsdecode(proc.stdout).strip()
        raise InvalidInputError(msg or f"git {' '.join(args[:2])} failed (rc={proc.returncode})")
    return proc


def _git_text(cwd: Path, *args: str, env_extra: dict[str, str] | None = None) -> str:
    proc = _git_run(cwd, *args, env_extra=env_extra, check=True)
    return os.fsdecode(proc.stdout).strip()


def _resolve_repo_root(cwd: Path | None = None) -> Path:
    start = (cwd or Path.cwd()).resolve()
    return Path(_git_text(start, "rev-parse", "--show-toplevel")).resolve()


def _resolve_git_common_dir(repo_root: Path) -> Path:
    return Path(_git_text(repo_root, "rev-parse", "--path-format=absolute", "--git-common-dir")).resolve()


def _default_uv_cache_dir() -> Path:
    env_cache = os.environ.get("UV_CACHE_DIR")
    if env_cache:
        return Path(env_cache).expanduser()
    xdg = os.environ.get("XDG_CACHE_HOME")
    if xdg:
        return Path(xdg).expanduser() / "uv"
    return Path.home() / ".cache" / "uv"


@functools.lru_cache(maxsize=1)
def _is_gnu_cp() -> bool:
    try:
        proc = subprocess.run(["cp", "--version"], capture_output=True, check=False)
    except OSError:
        return False
    return proc.returncode == 0 and b"GNU coreutils" in proc.stdout


def cow_copy(src: Path, dst: Path) -> None:
    """Copy a file or directory using copy-on-write when supported by the OS/filesystem."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        if dst.is_dir() and not dst.is_symlink():
            shutil.rmtree(dst)
        else:
            dst.unlink()

    if sys.platform == "darwin":
        proc = subprocess.run(["/bin/cp", "-PRc", str(src), str(dst)], capture_output=True, check=False)
        if proc.returncode == 0:
            return
        proc = subprocess.run(["/bin/cp", "-PR", str(src), str(dst)], capture_output=True, check=False)
        if proc.returncode != 0:
            raise InvalidInputError(os.fsdecode(proc.stderr).strip() or f"Failed copying {src} -> {dst}")
        return

    if sys.platform.startswith("linux"):
        cmd = (
            ["cp", "-a", "--reflink=auto", str(src), str(dst)]
            if _is_gnu_cp()
            else ["cp", "-a", str(src), str(dst)]
        )
        proc = subprocess.run(cmd, capture_output=True, check=False)
        if proc.returncode != 0:
            raise InvalidInputError(os.fsdecode(proc.stderr).strip() or f"Failed copying {src} -> {dst}")
        return

    if src.is_dir():
        shutil.copytree(src, dst, symlinks=True)
    else:
        shutil.copy2(src, dst)


def probe_cow(directory: Path | None = None) -> CowProbeResult:
    """Probe actual zero-copy CoW support and UV_CACHE_DIR same-mount parity for directory."""
    target = (directory or Path.cwd()).resolve()
    if not target.is_dir():
        raise InvalidInputError(f"Probe target is not a directory: {target}")

    fs_dev = target.stat().st_dev
    cow_supported = False
    mechanism = "copy"

    src_path: Path | None = None
    dst_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(dir=target, prefix=".legion-cow-probe-", delete=False) as tmp_file:
            tmp_file.write(b"legion-cow-probe\n")
            src_path = Path(tmp_file.name)
        dst_path = src_path.with_name(src_path.name + ".clone")

        if sys.platform == "darwin":
            proc = subprocess.run(
                ["/bin/cp", "-c", str(src_path), str(dst_path)],
                capture_output=True,
                check=False,
            )
            if proc.returncode == 0:
                cow_supported = True
                mechanism = "cp -c"
        elif sys.platform.startswith("linux") and _is_gnu_cp():
            proc = subprocess.run(
                ["cp", "--reflink=always", str(src_path), str(dst_path)],
                capture_output=True,
                check=False,
            )
            if proc.returncode == 0:
                cow_supported = True
                mechanism = "cp --reflink=always"
    finally:
        for p in (dst_path, src_path):
            if p is not None:
                with contextlib.suppress(OSError):
                    p.unlink()

    uv_cache = _default_uv_cache_dir()
    uv_cache_dev: int | None = None
    try:
        uv_cache.mkdir(parents=True, exist_ok=True)
        uv_cache_dev = uv_cache.stat().st_dev
    except OSError:
        uv_cache_dev = None

    return CowProbeResult(
        directory=str(target),
        fs_dev=fs_dev,
        mechanism=mechanism,
        cow_supported=cow_supported,
        uv_cache_dir=str(uv_cache),
        uv_cache_dev=uv_cache_dev,
        uv_cache_same_mount=(uv_cache_dev is not None and uv_cache_dev == fs_dev),
    )


def _validate_allowlist_entry(raw: str) -> str:
    cleaned = raw.strip()
    if not cleaned:
        raise InvalidInputError("Allowlist entry must be non-empty")
    p = Path(cleaned)
    if p.is_absolute() or ".." in p.parts:
        raise InvalidInputError(f"Allowlist entry must be repo-relative without '..': {raw!r}")
    for part in p.parts:
        if part in _FORBIDDEN_ALLOWLIST_PARTS:
            raise InvalidInputError(f"Forbidden path in worktree allowlist: {raw!r}")
    return p.as_posix()


def _resolve_allowlist(repo_root: Path, allow_csv: str | None) -> tuple[str, ...]:
    if allow_csv is not None:
        raw_items = [item.strip() for item in allow_csv.split(",") if item.strip()]
        entries = [_validate_allowlist_entry(item) for item in raw_items]
        return tuple(dict.fromkeys(entries))

    entries = list(DEFAULT_ALLOWLIST)
    wtallow = repo_root / ".wtallow"
    if wtallow.is_file():
        for raw_line in wtallow.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            entries.append(_validate_allowlist_entry(line))
    return tuple(dict.fromkeys(entries))


def _sqlite_safe_backup(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    src_conn = sqlite3.connect(src, timeout=5.0)
    try:
        dst_conn = sqlite3.connect(dst, timeout=5.0)
        try:
            src_conn.backup(dst_conn)
        finally:
            dst_conn.close()
    finally:
        src_conn.close()


def _copy_allowlisted_files(
    repo_root: Path,
    wt_dir: Path,
    allowlist: Sequence[str],
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    copied: list[str] = []
    warnings: list[str] = []
    for rel in allowlist:
        src = repo_root / rel
        if not src.exists():
            continue
        dst = wt_dir / rel
        suffix = src.suffix.lower()
        if src.is_file() and suffix in _DB_SUFFIXES:
            wal_path = Path(f"{src}-wal")
            if wal_path.is_file() and wal_path.stat().st_size > 0:
                if suffix in _SQLITE_SUFFIXES:
                    try:
                        _sqlite_safe_backup(src, dst)
                        msg = f"Detected non-empty WAL for {rel}; performed safe SQLite backup copy"
                        warnings.append(msg)
                        print(f"warning: {msg}", file=sys.stderr)
                        copied.append(rel)
                    except sqlite3.Error as exc:
                        msg = f"Skipped {rel}: dirty WAL detected and SQLite backup failed ({exc})"
                        warnings.append(msg)
                        print(f"warning: {msg}", file=sys.stderr)
                else:
                    msg = f"Skipped {rel}: non-empty -wal companion detected; refusing to clone dirty WAL DB"
                    warnings.append(msg)
                    print(f"warning: {msg}", file=sys.stderr)
                continue
        cow_copy(src, dst)
        copied.append(rel)
    return tuple(copied), tuple(warnings)


def _ensure_wt_env_excluded(git_common_dir: Path) -> None:
    exclude_path = git_common_dir / "info" / "exclude"
    exclude_path.parent.mkdir(parents=True, exist_ok=True)
    existing = exclude_path.read_text(encoding="utf-8") if exclude_path.is_file() else ""
    lines = [line.strip() for line in existing.splitlines()]
    if _WT_ENV_FILENAME not in lines:
        prefix = "" if (not existing or existing.endswith("\n")) else "\n"
        with exclude_path.open("a", encoding="utf-8") as fh:
            fh.write(f"{prefix}{_WT_ENV_FILENAME}\n")


def _write_wt_env(
    wt_dir: Path,
    *,
    stamp: str,
    port: int,
    lease_id: str | None,
    uv_cache_dir: str | None,
    scratch_env: dict[str, str] | None = None,
) -> Path:
    lines = [
        f"WT_STAMP={stamp}",
        f"WT_PORT={port}",
    ]
    if lease_id is not None:
        lines.append(f"WT_LEASE_ID={lease_id}")
    if uv_cache_dir is not None:
        lines.append(f"UV_CACHE_DIR={uv_cache_dir}")
    if scratch_env:
        for key in ("LEGION_SCRATCH_DIR", "TMPDIR", "TEMP", "TMP"):
            val = scratch_env.get(key)
            if val:
                lines.append(f"{key}={val}")
    env_path = wt_dir / _WT_ENV_FILENAME
    env_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return env_path


def _read_wt_env(wt_dir: Path) -> dict[str, str]:
    env_path = wt_dir / _WT_ENV_FILENAME
    if not env_path.is_file():
        return {}
    result: dict[str, str] = {}
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or "=" not in line:
            continue
        k, v = line.split("=", 1)
        result[k.strip()] = v.strip()
    return result


def _sync_uv_if_needed(
    wt_dir: Path,
    wt_base: Path,
    *,
    no_sync: bool,
    scratch_env: dict[str, str] | None = None,
) -> tuple[bool, str | None, list[str]]:
    warnings: list[str] = []
    if no_sync or not (wt_dir / "uv.lock").is_file() or shutil.which("uv") is None:
        return False, None, warnings

    wt_dev = wt_dir.stat().st_dev
    uv_cache = _default_uv_cache_dir()
    uv_remapped = False
    remapped_path: str | None = None
    try:
        uv_cache.mkdir(parents=True, exist_ok=True)
        cache_dev: int | None = uv_cache.stat().st_dev
    except OSError:
        cache_dev = None

    env = dict(os.environ)
    if scratch_env:
        env.update(scratch_env)
    if cache_dev is None or cache_dev != wt_dev:
        local_cache = wt_base / ".uv-cache"
        local_cache.mkdir(parents=True, exist_ok=True)
        uv_remapped = True
        remapped_path = str(local_cache)
        env["UV_CACHE_DIR"] = remapped_path

    proc = subprocess.run(
        ["uv", "sync", "--frozen", "--offline", "--quiet"],
        cwd=wt_dir,
        env=env,
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        proc = subprocess.run(
            ["uv", "sync", "--frozen", "--quiet"],
            cwd=wt_dir,
            env=env,
            capture_output=True,
            check=False,
        )
        if proc.returncode != 0:
            err = os.fsdecode(proc.stderr).strip() or f"uv sync exited {proc.returncode}"
            warnings.append(f"uv sync failed: {err}")
            print(f"warning: uv sync failed: {err}", file=sys.stderr)
    return uv_remapped, remapped_path, warnings


def _parse_worktree_porcelain(repo_root: Path) -> list[dict[str, Any]]:
    raw = _git_text(repo_root, "worktree", "list", "--porcelain")
    entries: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    for line in raw.splitlines():
        if not line.strip():
            if current is not None:
                entries.append(current)
                current = None
            continue
        if line.startswith("worktree "):
            if current is not None:
                entries.append(current)
            current = {
                "path": str(Path(line[len("worktree ") :]).resolve()),
                "head": None,
                "branch": None,
                "locked": False,
                "prunable": False,
            }
        elif current is not None:
            if line.startswith("HEAD "):
                current["head"] = line[len("HEAD ") :].strip()
            elif line.startswith("branch "):
                ref = line[len("branch ") :].strip()
                current["branch"] = ref.removeprefix("refs/heads/")
            elif line == "locked" or line.startswith("locked "):
                current["locked"] = True
            elif line == "prunable" or line.startswith("prunable "):
                current["prunable"] = True
    if current is not None:
        entries.append(current)
    return entries


def _is_worktree_dirty(wt_dir: Path) -> bool:
    proc = _git_run(wt_dir, "status", "--porcelain=v1", "-uall", check=True)
    for line in os.fsdecode(proc.stdout).splitlines():
        if len(line) < 4:
            continue
        path_part = line[3:].strip()
        if path_part == _WT_ENV_FILENAME:
            continue
        return True
    return False


def resolve_wt_base(repo_root: Path, wt_base_dir: Path | None = None) -> Path:
    """Resolve the worktree base directory (defaults to `<repo_parent>/.wt` for same-mount CoW)."""
    if wt_base_dir is not None:
        return wt_base_dir.expanduser().resolve()
    return repo_root.parent / ".wt"


def _resolve_wt_target(
    stamp_or_path: str,
    *,
    cwd: Path | None = None,
    wt_base_dir: Path | None = None,
) -> tuple[Path, Path, str, str | None, bool]:
    """Return (repo_root, wt_dir, stamp, branch, locked)."""
    repo_root = _resolve_repo_root(cwd)
    worktrees = _parse_worktree_porcelain(repo_root)
    candidate_path = Path(stamp_or_path).expanduser()
    resolved_candidate = candidate_path.resolve() if candidate_path.exists() else None

    wt_base = resolve_wt_base(repo_root, wt_base_dir)
    expected_from_stamp = (wt_base / f"{repo_root.name}-{stamp_or_path}").resolve()

    matched: dict[str, Any] | None = None
    for entry in worktrees:
        entry_path = Path(str(entry["path"])).resolve()
        if resolved_candidate is not None and entry_path == resolved_candidate:
            matched = entry
            break
        if entry_path == expected_from_stamp:
            matched = entry
            break
        branch = entry.get("branch")
        if isinstance(branch, str) and branch.endswith(f"/{stamp_or_path}"):
            matched = entry
            break

    if matched is None:
        raise InvalidInputError(f"Worktree not found for {stamp_or_path!r}")

    wt_dir = Path(str(matched["path"])).resolve()
    env_map = _read_wt_env(wt_dir)
    stamp = env_map.get("WT_STAMP")
    if not stamp:
        stamp = wt_dir.name.removeprefix(f"{repo_root.name}-")
    branch_val = matched.get("branch")
    branch_str = str(branch_val) if isinstance(branch_val, str) else None
    return repo_root, wt_dir, stamp, branch_str, bool(matched.get("locked", False))


def _copy_index_to_temp(wt_dir: Path, temp_dir: Path) -> Path:
    index_rel = _git_text(wt_dir, "rev-parse", "--git-path", "index")
    live_index = (wt_dir / index_rel).resolve() if not Path(index_rel).is_absolute() else Path(index_rel)
    temp_index = temp_dir / "index"
    if live_index.is_file():
        shutil.copy2(live_index, temp_index)
    else:
        _git_run(wt_dir, "read-tree", "HEAD", env_extra={"GIT_INDEX_FILE": str(temp_index)})
    return temp_index


def create_wt(
    *,
    stamp: str | None = None,
    lease_id: str | None = None,
    branch_prefix: str = "agent",
    allow_csv: str | None = None,
    no_sync: bool = False,
    cwd: Path | None = None,
    state_dir: Path | None = None,
    wt_base_dir: Path | None = None,
    scratch_env: dict[str, str] | None = None,
) -> WtCreateResult:
    """Create a same-mount isolated Git worktree with CoW bootstrap and optional lease linkage."""
    started = time.monotonic()
    repo_root = _resolve_repo_root(cwd)
    git_common_dir = _resolve_git_common_dir(repo_root)
    wt_stamp = _validate_stamp(stamp) if stamp is not None else _generate_stamp()
    prefix = branch_prefix.strip().strip("/")
    if not prefix:
        raise InvalidInputError("branch_prefix must be non-empty")

    allowlist = _resolve_allowlist(repo_root, allow_csv)
    wt_base = resolve_wt_base(repo_root, wt_base_dir)
    wt_dir = (wt_base / f"{repo_root.name}-{wt_stamp}").resolve()
    if wt_dir.is_relative_to(repo_root):
        raise InvalidInputError(f"Worktree directory must be outside the repository: {wt_dir}")
    wt_base.mkdir(parents=True, exist_ok=True)
    branch = f"{prefix}/{wt_stamp}"

    if wt_dir.exists():
        raise InvalidInputError(f"Worktree directory already exists: {wt_dir}")

    _git_run(repo_root, "worktree", "add", "-b", branch, str(wt_dir), "HEAD")

    probe = probe_cow(wt_dir)
    copied_files, copy_warnings = _copy_allowlisted_files(repo_root, wt_dir, allowlist)
    uv_remapped, uv_cache_dir, uv_warnings = _sync_uv_if_needed(
        wt_dir, wt_base, no_sync=no_sync, scratch_env=scratch_env
    )

    port = compute_wt_port(wt_stamp)
    _write_wt_env(
        wt_dir,
        stamp=wt_stamp,
        port=port,
        lease_id=lease_id,
        uv_cache_dir=uv_cache_dir,
        scratch_env=scratch_env,
    )
    _ensure_wt_env_excluded(git_common_dir)

    if lease_id is not None and state_dir is not None:
        store = CoordStore(state_dir / "state" / "coord.sqlite3")
        store.bind_lease_worktree(lease_id, worktree_path=str(wt_dir), branch=branch)

    duration_ms = round((time.monotonic() - started) * 1000.0, 2)
    if state_dir is not None:
        logger = TelemetryLogger(state_dir / "telemetry")
        logger.append_worktree_event(
            {
                "schema_version": SCHEMA_VERSION,
                "event": "wt.create",
                "event_id": str(uuid.uuid4()),
                "recorded_at_utc": format_utc(datetime.now(UTC)),
                "stamp": wt_stamp,
                "lease_id": lease_id,
                "repo": str(repo_root),
                "wt_dir": str(wt_dir),
                "branch": branch,
                "cow_supported": probe.cow_supported,
                "uv_cache_remapped": uv_remapped,
                "duration_ms": duration_ms,
            }
        )

    return WtCreateResult(
        stamp=wt_stamp,
        repo=str(repo_root),
        wt_dir=str(wt_dir),
        branch=branch,
        port=port,
        lease_id=lease_id,
        cow_supported=probe.cow_supported,
        uv_cache_remapped=uv_remapped,
        uv_cache_dir=uv_cache_dir,
        copied_files=copied_files,
        warnings=(*copy_warnings, *uv_warnings),
        duration_ms=duration_ms,
        scratch_dir=(scratch_env or {}).get("LEGION_SCRATCH_DIR"),
    )


def diff_wt(
    stamp_or_path: str,
    *,
    stat_only: bool = False,
    cwd: Path | None = None,
    wt_base_dir: Path | None = None,
) -> bytes:
    """Emit a binary diff (or --stat) of tracked + untracked changes excluding .wt-env without mutating index."""
    _, wt_dir, _, _, _ = _resolve_wt_target(stamp_or_path, cwd=cwd, wt_base_dir=wt_base_dir)
    with tempfile.TemporaryDirectory(prefix="legion-wt-idx-") as tmp:
        temp_index = _copy_index_to_temp(wt_dir, Path(tmp))
        env_extra = {"GIT_INDEX_FILE": str(temp_index)}
        untracked_raw = _git_run(
            wt_dir,
            "ls-files",
            "--others",
            "--exclude-standard",
            "-z",
            env_extra=env_extra,
        ).stdout
        untracked = [
            os.fsdecode(item)
            for item in untracked_raw.split(b"\x00")
            if item and os.fsdecode(item) != _WT_ENV_FILENAME
        ]
        if untracked:
            _git_run(wt_dir, "add", "-N", "--", *untracked, env_extra=env_extra)
        diff_args = (
            ("diff", "--stat", "HEAD", "--", ".", f":(exclude){_WT_ENV_FILENAME}")
            if stat_only
            else ("diff", "--binary", "HEAD", "--", ".", f":(exclude){_WT_ENV_FILENAME}")
        )
        return _git_run(wt_dir, *diff_args, env_extra=env_extra).stdout


def _ancestor_pids() -> set[int]:
    ancestors: set[int] = {os.getpid()}
    curr = os.getppid()
    seen = 0
    while curr > 1 and curr not in ancestors and seen < 64:
        ancestors.add(curr)
        seen += 1
        next_ppid = 0
        if sys.platform.startswith("linux"):
            stat_file = Path(f"/proc/{curr}/stat")
            try:
                content = stat_file.read_text(encoding="utf-8")
                rparen = content.rfind(")")
                if rparen != -1:
                    fields = content[rparen + 2 :].split()
                    if len(fields) >= 2:
                        next_ppid = int(fields[1])
            except (OSError, ValueError):
                next_ppid = 0
        else:
            try:
                proc = subprocess.run(
                    ["ps", "-o", "ppid=", "-p", str(curr)],
                    capture_output=True,
                    check=False,
                )
                if proc.returncode == 0:
                    next_ppid = int(os.fsdecode(proc.stdout).strip())
            except (OSError, ValueError):
                next_ppid = 0
        curr = next_ppid
    return ancestors


def _has_active_tty(pid: int) -> bool:
    try:
        proc = subprocess.run(["ps", "-o", "tty=", "-p", str(pid)], capture_output=True, check=False)
    except OSError:
        return False
    if proc.returncode != 0:
        return False
    tty = os.fsdecode(proc.stdout).strip()
    return tty not in {"?", "??", "-", ""}


def _find_cwd_pids(wt_dir: Path) -> list[int]:
    target = wt_dir.resolve()
    pids: set[int] = set()
    if sys.platform.startswith("linux"):
        proc_root = Path("/proc")
        if proc_root.is_dir():
            for entry in proc_root.iterdir():
                if not entry.name.isdigit():
                    continue
                pid = int(entry.name)
                try:
                    cwd_link = (entry / "cwd").readlink().resolve()
                except OSError:
                    continue
                if cwd_link == target or cwd_link.is_relative_to(target):
                    pids.add(pid)
    elif sys.platform == "darwin" and shutil.which("lsof") is not None:
        proc = subprocess.run(
            ["lsof", "-a", "-d", "cwd", "+D", str(target), "-Fp"],
            capture_output=True,
            check=False,
        )
        if proc.stdout:
            for line in os.fsdecode(proc.stdout).splitlines():
                if line.startswith("p") and line[1:].isdigit():
                    pids.add(int(line[1:]))
    return sorted(pids)


def _reap_orphan_processes(wt_dir: Path) -> tuple[int, ...]:
    ancestors = _ancestor_pids()
    candidates = [pid for pid in _find_cwd_pids(wt_dir) if pid not in ancestors and not _has_active_tty(pid)]
    if not candidates:
        return ()

    signaled: list[int] = []
    for pid in candidates:
        try:
            os.kill(pid, signal.SIGTERM)
            signaled.append(pid)
        except ProcessLookupError:
            continue
        except PermissionError:
            continue

    deadline = time.monotonic() + 1.0
    alive = list(signaled)
    while alive and time.monotonic() < deadline:
        still_alive: list[int] = []
        for pid in alive:
            try:
                os.kill(pid, 0)
                still_alive.append(pid)
            except ProcessLookupError:
                continue
            except PermissionError:
                still_alive.append(pid)
        alive = still_alive
        if alive:
            time.sleep(0.05)

    for pid in alive:
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.kill(pid, signal.SIGKILL)

    return tuple(signaled)


def _create_backup_ref(wt_dir: Path, stamp: str) -> str:
    head_sha = _git_text(wt_dir, "rev-parse", "HEAD")
    with tempfile.TemporaryDirectory(prefix="legion-wt-bkp-") as tmp:
        temp_index = _copy_index_to_temp(wt_dir, Path(tmp))
        env_extra = {"GIT_INDEX_FILE": str(temp_index)}
        _git_run(wt_dir, "add", "-A", env_extra=env_extra)
        _git_run(
            wt_dir,
            "rm",
            "--cached",
            "--ignore-unmatch",
            "-q",
            "--",
            _WT_ENV_FILENAME,
            env_extra=env_extra,
        )
        tree_sha = _git_text(wt_dir, "write-tree", env_extra=env_extra)
        commit_sha = _git_text(
            wt_dir,
            "commit-tree",
            tree_sha,
            "-p",
            head_sha,
            "-m",
            f"wt-backup: {stamp}",
            env_extra=env_extra,
        )
    backup_ref = f"refs/wt-backup/{stamp}"
    _git_run(wt_dir, "update-ref", backup_ref, commit_sha)
    print(
        f"Saved dirty worktree snapshot to {backup_ref} ({commit_sha[:12]}). "
        f"Recover with: git show {backup_ref}:<path> or git checkout -b recover-{stamp} {backup_ref}",
        file=sys.stderr,
    )
    return backup_ref


def _patch_id(repo_root: Path, diff_bytes: bytes) -> str | None:
    if not diff_bytes.strip():
        return None
    proc = _git_run(repo_root, "patch-id", "--stable", input_bytes=diff_bytes, check=False)
    if proc.returncode != 0:
        return None
    parts = os.fsdecode(proc.stdout).strip().split()
    return parts[0] if parts else None


def _is_branch_merged(repo_root: Path, branch: str) -> bool:
    target_proc = _git_run(repo_root, "symbolic-ref", "--short", "HEAD", check=False)
    target = os.fsdecode(target_proc.stdout).strip() if target_proc.returncode == 0 else "HEAD"
    if target == branch:
        return False

    # 1. Direct ancestor of target
    if _git_run(repo_root, "merge-base", "--is-ancestor", branch, target, check=False).returncode == 0:
        return True

    # 2. Empty symmetric/three-dot diff
    if _git_run(repo_root, "diff", "--quiet", f"{target}...{branch}", check=False).returncode == 0:
        return True

    # 3. merge-tree --write-tree produces the exact same tree as target (squash merge detection)
    mt_proc = _git_run(repo_root, "merge-tree", "--write-tree", target, branch, check=False)
    if mt_proc.returncode == 0:
        merged_tree = os.fsdecode(mt_proc.stdout).splitlines()[0].strip()
        target_tree = _git_text(repo_root, "rev-parse", f"{target}^{{tree}}")
        if merged_tree and merged_tree == target_tree:
            return True

    # 4. patch-id match against commits on target since merge-base
    mb_proc = _git_run(repo_root, "merge-base", target, branch, check=False)
    if mb_proc.returncode == 0:
        merge_base = os.fsdecode(mb_proc.stdout).strip()
        branch_diff = _git_run(repo_root, "diff", merge_base, branch, check=False).stdout
        branch_pid = _patch_id(repo_root, branch_diff)
        if branch_pid is not None:
            rev_proc = _git_run(
                repo_root,
                "rev-list",
                "--max-count=100",
                f"{merge_base}..{target}",
                check=False,
            )
            if rev_proc.returncode == 0:
                for commit in os.fsdecode(rev_proc.stdout).splitlines():
                    c = commit.strip()
                    if not c:
                        continue
                    c_diff = _git_run(repo_root, "diff-tree", "-p", c, check=False).stdout
                    if _patch_id(repo_root, c_diff) == branch_pid:
                        return True

    return False


def teardown_wt(
    stamp_or_path: str,
    *,
    no_backup: bool = False,
    delete_branch: bool = False,
    prune_merged: bool = False,
    force_locked: bool = False,
    cwd: Path | None = None,
    state_dir: Path | None = None,
    wt_base_dir: Path | None = None,
) -> WtTeardownResult:
    """Safely snapshot, reap orphans, remove worktree, optionally prune branch, and emit telemetry."""
    started = time.monotonic()
    repo_root, wt_dir, stamp, branch, locked = _resolve_wt_target(
        stamp_or_path, cwd=cwd, wt_base_dir=wt_base_dir
    )
    if wt_dir == repo_root:
        raise WorktreePolicyError("Refusing to tear down primary repository worktree")
    if locked and not force_locked:
        raise WorktreePolicyError(f"Worktree is locked: {wt_dir} (pass --force-locked to override)")

    env_map = _read_wt_env(wt_dir)
    lease_id = env_map.get("WT_LEASE_ID") or None

    backup_ref: str | None = None
    if not no_backup and _is_worktree_dirty(wt_dir):
        backup_ref = _create_backup_ref(wt_dir, stamp)

    reaped_pids = _reap_orphan_processes(wt_dir)

    remove_args = (
        ("worktree", "remove", "--force", "--force", str(wt_dir))
        if force_locked
        else ("worktree", "remove", "--force", str(wt_dir))
    )
    _git_run(repo_root, *remove_args)
    _git_run(repo_root, "worktree", "prune")

    branch_deleted = False
    if branch and (delete_branch or (prune_merged and _is_branch_merged(repo_root, branch))):
        _git_run(repo_root, "branch", "-D", branch)
        branch_deleted = True

    if state_dir is not None:
        store = CoordStore(state_dir / "state" / "coord.sqlite3")
        updated_lease = store.mark_lease_worktree_torn_down(
            worktree_path=str(wt_dir),
            lease_id=lease_id,
        )
        if lease_id is None and updated_lease is not None:
            lease_id = updated_lease.lease_id

    duration_ms = round((time.monotonic() - started) * 1000.0, 2)
    if state_dir is not None:
        logger = TelemetryLogger(state_dir / "telemetry")
        logger.append_worktree_event(
            {
                "schema_version": SCHEMA_VERSION,
                "event": "wt.teardown",
                "event_id": str(uuid.uuid4()),
                "recorded_at_utc": format_utc(datetime.now(UTC)),
                "stamp": stamp,
                "lease_id": lease_id,
                "repo": str(repo_root),
                "wt_dir": str(wt_dir),
                "branch": branch,
                "backup_ref": backup_ref,
                "reaped_pids": list(reaped_pids),
                "branch_deleted": branch_deleted,
                "duration_ms": duration_ms,
            }
        )

    return WtTeardownResult(
        stamp=stamp,
        repo=str(repo_root),
        wt_dir=str(wt_dir),
        branch=branch,
        lease_id=lease_id,
        backup_ref=backup_ref,
        reaped_pids=reaped_pids,
        branch_deleted=branch_deleted,
        duration_ms=duration_ms,
    )


def list_wt(
    *,
    cwd: Path | None = None,
    state_dir: Path | None = None,
) -> WtListResult:
    """List active worktrees, linked SQLite lease status, dirty state, and refs/wt-backup/*."""
    repo_root = _resolve_repo_root(cwd)
    raw_wts = _parse_worktree_porcelain(repo_root)

    lease_by_path: dict[str, tuple[str, str, str | None]] = {}
    if state_dir is not None:
        db_path = state_dir / "state" / "coord.sqlite3"
        if db_path.is_file():
            store = CoordStore(db_path)
            for lease in store.list_worktree_leases():
                if lease.worktree_path and lease.worktree_path not in lease_by_path:
                    lease_by_path[lease.worktree_path] = (
                        lease.lease_id,
                        lease.state.value,
                        lease.worktree_state,
                    )

    entries: list[WtEntry] = []
    for item in raw_wts:
        wt_path_str = str(item["path"])
        wt_path = Path(wt_path_str)
        dirty = _is_worktree_dirty(wt_path) if wt_path.is_dir() else False
        lease_info = lease_by_path.get(wt_path_str)
        entries.append(
            WtEntry(
                path=wt_path_str,
                head=str(item["head"]) if item.get("head") else None,
                branch=str(item["branch"]) if item.get("branch") else None,
                locked=bool(item.get("locked", False)),
                dirty=dirty,
                lease_id=lease_info[0] if lease_info else None,
                lease_state=lease_info[1] if lease_info else None,
                worktree_state=lease_info[2] if lease_info else None,
            )
        )

    bkp_proc = _git_run(
        repo_root,
        "for-each-ref",
        "--format=%(refname)",
        "refs/wt-backup/",
        check=False,
    )
    backup_refs = tuple(line.strip() for line in os.fsdecode(bkp_proc.stdout).splitlines() if line.strip())
    return WtListResult(
        repo=str(repo_root),
        worktrees=tuple(entries),
        backup_refs=backup_refs,
    )
