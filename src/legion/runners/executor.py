"""Worktree-isolated single-worker execution engine for `legion run`."""

from __future__ import annotations

import contextlib
import os
import shutil
import signal
import subprocess
import time
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from legion.domain.errors import InvalidInputError, RunnerBinaryNotFoundError
from legion.domain.models import SCHEMA_VERSION, format_utc
from legion.runners.shims import (
    CONTAINMENT_TRAILER,
    HarnessSpec,
    build_shim_argv,
    resolve_harness,
)
from legion.state.store import CoordStore
from legion.telemetry.logger import TelemetryLogger
from legion.wt.engine import (
    _git_text,
    _read_wt_env,
    _reap_orphan_processes,
    _resolve_repo_root,
    _resolve_wt_target,
    create_wt,
    resolve_wt_base,
)


@dataclass(frozen=True)
class RunResult:
    run_id: str
    stamp: str
    repo: str
    wt_dir: str
    branch: str | None
    base_sha: str
    harness: str
    binary: str
    model: str | None
    lease_id: str | None
    log_path: str
    worker_exit_code: int | None
    gate_cmd: str | None
    gate_passed: bool | None
    gate_exit_code: int | None
    timed_out: bool
    duration_ms: float

    @property
    def exit_code(self) -> int:
        if self.timed_out:
            return 124
        if self.worker_exit_code is None:
            return 1
        if self.worker_exit_code != 0:
            return self.worker_exit_code
        if self.gate_cmd is not None and not self.gate_passed:
            return self.gate_exit_code if self.gate_exit_code not in (None, 0) else 1
        return 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "run_id": self.run_id,
            "stamp": self.stamp,
            "repo": self.repo,
            "wt_dir": self.wt_dir,
            "branch": self.branch,
            "base_sha": self.base_sha,
            "harness": self.harness,
            "binary": self.binary,
            "model": self.model,
            "lease_id": self.lease_id,
            "log_path": self.log_path,
            "worker_exit_code": self.worker_exit_code,
            "gate_cmd": self.gate_cmd,
            "gate_passed": self.gate_passed,
            "gate_exit_code": self.gate_exit_code,
            "timed_out": self.timed_out,
            "exit_code": self.exit_code,
            "duration_ms": self.duration_ms,
        }


def _terminate_process_group(proc: subprocess.Popen[bytes], *, grace_sec: float = 1.0) -> None:
    with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
        os.killpg(proc.pid, signal.SIGTERM)
    try:
        proc.wait(timeout=grace_sec)
    except subprocess.TimeoutExpired:
        with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
            os.killpg(proc.pid, signal.SIGKILL)
        with contextlib.suppress(subprocess.TimeoutExpired):
            proc.wait(timeout=2.0)


def _resolve_from_lease(
    state_dir: Path | None,
    lease_id: str | None,
    *,
    provider: str | None,
    model: str | None,
) -> tuple[str | None, str | None]:
    if state_dir is None or lease_id is None:
        return provider, model
    db_path = state_dir / "state" / "coord.sqlite3"
    if not db_path.is_file():
        return provider, model
    store = CoordStore(db_path)
    resolved_provider = provider
    resolved_model = model
    with contextlib.suppress(InvalidInputError):
        disp = store.get_dispatch(lease_id=lease_id)
        if resolved_provider is None:
            resolved_provider = disp.provider.value
        if resolved_model is None:
            resolved_model = disp.model
    if resolved_provider is None:
        lease = store.get_lease(lease_id)
        if lease is not None:
            resolved_provider = lease.provider.value
    return resolved_provider, resolved_model


def _prepare_prompt(prompt: str, *, raw_prompt: bool) -> str:
    cleaned = prompt.strip()
    if not cleaned:
        raise InvalidInputError("Task prompt must be non-empty")
    if raw_prompt:
        return cleaned
    return f"{cleaned}\n\n{CONTAINMENT_TRAILER}"


def run_shim(
    *,
    prompt: str,
    harness: str | None = None,
    provider: str | None = None,
    model: str | None = None,
    effort: str | None = None,
    lease_id: str | None = None,
    wt: str | None = None,
    stamp: str | None = None,
    branch_prefix: str = "agent",
    allow_csv: str | None = None,
    no_sync: bool = False,
    gate_cmd: str | None = None,
    max_turns: int = 15,
    timeout_sec: float | None = None,
    raw_prompt: bool = False,
    cwd: Path | None = None,
    state_dir: Path | None = None,
    wt_base_dir: Path | None = None,
    scratch_env: dict[str, str] | None = None,
) -> RunResult:
    """Execute a single headless worker inside an isolated `legion wt` worktree."""
    if timeout_sec is not None and timeout_sec <= 0:
        raise InvalidInputError(f"timeout_sec must be > 0, got {timeout_sec}")

    started = time.monotonic()
    full_prompt = _prepare_prompt(prompt, raw_prompt=raw_prompt)

    eff_provider, eff_model = _resolve_from_lease(
        state_dir,
        lease_id,
        provider=provider,
        model=model,
    )
    spec: HarnessSpec = resolve_harness(
        harness=harness,
        provider=eff_provider,
        model=eff_model,
    )

    binary_path = shutil.which(spec.binary)
    if binary_path is None:
        raise RunnerBinaryNotFoundError(
            f"Required binary {spec.binary!r} for harness {spec.name!r} not found on PATH"
        )

    # Resolve existing worktree if --wt is given (or --stamp matches an existing worktree),
    # otherwise create a fresh same-mount worktree via `legion wt`.
    repo_root = _resolve_repo_root(cwd)
    wt_target = wt
    if wt_target is not None:
        repo_root, wt_dir, wt_stamp, branch, _ = _resolve_wt_target(
            wt_target, cwd=repo_root, wt_base_dir=wt_base_dir
        )
        if lease_id is not None and state_dir is not None:
            store = CoordStore(state_dir / "state" / "coord.sqlite3")
            with contextlib.suppress(InvalidInputError):
                store.bind_lease_worktree(
                    lease_id,
                    worktree_path=str(wt_dir),
                    branch=branch or "",
                )
    else:
        created = create_wt(
            stamp=stamp,
            lease_id=lease_id,
            branch_prefix=branch_prefix,
            allow_csv=allow_csv,
            no_sync=no_sync,
            cwd=repo_root,
            state_dir=state_dir,
            wt_base_dir=wt_base_dir,
            scratch_env=scratch_env,
        )
        wt_dir = Path(created.wt_dir)
        wt_stamp = created.stamp
        branch = created.branch

    base_sha = _git_text(wt_dir, "rev-parse", "HEAD")

    # Build child environment from current env + scratch env + .wt-env + harness guards.
    wt_env = _read_wt_env(wt_dir)
    child_env = dict(os.environ)
    if scratch_env:
        child_env.update(scratch_env)
    child_env.update(wt_env)
    child_env.update(spec.extra_env)

    argv = build_shim_argv(
        spec,
        binary_path=binary_path,
        prompt=full_prompt,
        model=eff_model,
        effort=effort,
        gate_cmd=gate_cmd if spec.supports_native_gate else None,
        max_turns=max_turns,
    )

    # Deterministic log path outside the git tree.
    wt_base = resolve_wt_base(repo_root, wt_base_dir)
    logs_dir = wt_base / ".logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    log_path = (logs_dir / f"{repo_root.name}-{wt_stamp}.log").resolve()

    worker_exit_code: int | None = None
    timed_out = False
    with log_path.open("wb") as log_fh:
        proc = subprocess.Popen(
            list(argv),
            cwd=wt_dir,
            env=child_env,
            stdin=subprocess.DEVNULL,
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            worker_exit_code = proc.wait(timeout=timeout_sec)
        except subprocess.TimeoutExpired:
            timed_out = True
            _terminate_process_group(proc)
            _reap_orphan_processes(wt_dir)
            worker_exit_code = proc.returncode

    gate_passed: bool | None = None
    gate_exit_code: int | None = None
    if gate_cmd is not None and not timed_out and worker_exit_code == 0:
        with log_path.open("ab") as log_fh:
            header = f"\n=== legion run outer gate: {gate_cmd} ===\n".encode()
            log_fh.write(header)
            log_fh.flush()
            gate_proc = subprocess.Popen(
                ["bash", "-lc", gate_cmd],
                cwd=wt_dir,
                env=child_env,
                stdin=subprocess.DEVNULL,
                stdout=log_fh,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            try:
                gate_exit_code = gate_proc.wait(timeout=timeout_sec)
                gate_passed = gate_exit_code == 0
            except subprocess.TimeoutExpired:
                timed_out = True
                _terminate_process_group(gate_proc)
                _reap_orphan_processes(wt_dir)
                gate_exit_code = gate_proc.returncode
                gate_passed = False

    duration_ms = round((time.monotonic() - started) * 1000.0, 2)
    run_id = f"run_{uuid.uuid4().hex[:16]}"
    now_str = format_utc(datetime.now(UTC))

    if state_dir is not None:
        store = CoordStore(state_dir / "state" / "coord.sqlite3")
        store.record_runner_run(
            run_id=run_id,
            stamp=wt_stamp,
            lease_id=lease_id,
            harness=spec.name,
            model=eff_model,
            wt_dir=str(wt_dir),
            log_path=str(log_path),
            worker_exit_code=worker_exit_code,
            gate_passed=gate_passed,
            gate_exit_code=gate_exit_code,
            timed_out=timed_out,
            duration_ms=duration_ms,
            recorded_at_utc=now_str,
        )
        logger = TelemetryLogger(state_dir / "telemetry")
        logger.append_run_event(
            {
                "schema_version": SCHEMA_VERSION,
                "event": "run.complete",
                "event_id": str(uuid.uuid4()),
                "recorded_at_utc": now_str,
                "run_id": run_id,
                "stamp": wt_stamp,
                "lease_id": lease_id,
                "harness": spec.name,
                "model": eff_model,
                "wt_dir": str(wt_dir),
                "log_path": str(log_path),
                "worker_exit_code": worker_exit_code,
                "gate_passed": gate_passed,
                "timed_out": timed_out,
                "duration_ms": duration_ms,
            }
        )

    return RunResult(
        run_id=run_id,
        stamp=wt_stamp,
        repo=str(repo_root),
        wt_dir=str(wt_dir),
        branch=branch,
        base_sha=base_sha,
        harness=spec.name,
        binary=spec.binary,
        model=eff_model,
        lease_id=lease_id,
        log_path=str(log_path),
        worker_exit_code=worker_exit_code,
        gate_cmd=gate_cmd,
        gate_passed=gate_passed,
        gate_exit_code=gate_exit_code,
        timed_out=timed_out,
        duration_ms=duration_ms,
    )
