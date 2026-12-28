"""Execute a worker in a guarded worktree or review the source repository."""

import contextlib
import json
import math
import os
import shutil
import subprocess
import threading
import time
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from legion.config import LegionConfig
from legion.domain.errors import InvalidInputError, LegionError
from legion.domain.models import Privacy
from legion.exec.runner import ExecRunResult, _reap_process_group
from legion.worker import pi_policy
from legion.worker.adapters import (
    WorkerCommandSpec,
    WorkerMode,
    WorkerProvider,
    build_worker_command,
    build_worker_prompt,
)
from legion.worker.usage import WorkerUsage, parse_worker_output
from legion.worktree import WorktreeCheckResult, check_worktree, create_worktree_job
from legion.worktree.guard import _head, _revision
from legion.worktree.policy import validate_repo_rel_path


@dataclass(frozen=True)
class WorkerRunResult:
    job_id: str
    job_dir: str
    provider: WorkerProvider
    mode: WorkerMode
    base_head: str
    worktree_path: str | None
    exit_code: int | None
    timed_out: bool
    spawn_error: str | None
    duration_sec: float
    report_path: str
    stdout_log: str
    stderr_log: str
    check_result: WorktreeCheckResult | None
    usage: WorkerUsage | None = None
    dispatch_id: str | None = None
    lease_state: str | None = None
    recorded_event_id: str | None = None
    recorded_outcome: str | None = None
    diagnostics: dict[str, object] | None = None


def _execute(
    spec: WorkerCommandSpec,
    executable: str,
    cwd: Path,
    stdout_log: Path,
    stderr_log: Path,
    timeout_sec: float | None,
    *,
    heartbeat_interval_sec: float | None = None,
    on_heartbeat: Callable[[], None] | None = None,
) -> ExecRunResult:
    start = time.monotonic()
    stdin = spec.stdin_text.encode() if spec.stdin_text is not None else None
    stop_heartbeat = threading.Event()
    hb_thread: threading.Thread | None = None

    with stdout_log.open("wb") as stdout, stderr_log.open("wb") as stderr:
        try:
            proc = subprocess.Popen(
                spec.argv,
                executable=executable,
                cwd=cwd,
                env=spec.env if spec.provider == "pi" else {**os.environ, **spec.env},
                stdin=subprocess.PIPE if stdin is not None else subprocess.DEVNULL,
                stdout=stdout,
                stderr=subprocess.DEVNULL if spec.provider == "pi" else stderr,
                start_new_session=True,
            )
        except OSError as exc:
            return ExecRunResult(None, False, None, time.monotonic() - start, spawn_error=str(exc))

        if on_heartbeat is not None and heartbeat_interval_sec is not None and heartbeat_interval_sec > 0:
            hb_cb = on_heartbeat
            hb_iv = heartbeat_interval_sec

            def _heartbeat_loop() -> None:
                while not stop_heartbeat.wait(hb_iv):
                    with contextlib.suppress(LegionError, OSError):
                        hb_cb()

            hb_thread = threading.Thread(target=_heartbeat_loop, name="legion-worker-hb", daemon=True)
            hb_thread.start()

        timed_out = False
        with proc:
            try:
                proc.communicate(input=stdin, timeout=timeout_sec)
            except subprocess.TimeoutExpired:
                timed_out = True
                _reap_process_group(proc, grace_sec=1.0)
            finally:
                stop_heartbeat.set()
                if hb_thread is not None:
                    hb_thread.join(timeout=1.0)
                _reap_process_group(proc, grace_sec=1.0)
    return ExecRunResult(proc.returncode, timed_out, None, time.monotonic() - start)


def run_worker(
    repo_root: Path,
    state_dir: Path,
    provider: WorkerProvider,
    mode: WorkerMode,
    task: str,
    *,
    owned_paths: Sequence[str] = (),
    read_paths: Sequence[str] = (),
    pi_config: LegionConfig | None = None,
    pi_task_id: str | None = None,
    pi_privacy: Privacy = Privacy.PRIVATE,
    locked_test_paths: Sequence[str] = (),
    model: str | None = None,
    effort: str | None = None,
    gate_cmd: str | None = None,
    max_turns: int = 15,
    timeout_sec: float | None = None,
    allow_symlinks: bool = False,
    allow_submodules: bool = False,
    strict_ignored: bool = False,
    strict_suppressions: bool = False,
    job_id: str | None = None,
    heartbeat_interval_sec: float | None = None,
    on_heartbeat: Callable[[], None] | None = None,
) -> WorkerRunResult:
    markers = ("LEGION_WORKER_ACTIVE", "GEMINI_CODEX_WORKER", "LEGION_AGY_WORKER")
    if any(os.environ.get(key) == "1" for key in markers):
        raise InvalidInputError("Nested worker execution refused")
    if timeout_sec is not None and (not math.isfinite(timeout_sec) or timeout_sec <= 0):
        raise InvalidInputError("timeout_sec must be positive and finite")
    if max_turns < 1:
        raise InvalidInputError("max_turns must be at least 1")
    if provider == "pi":
        if pi_config is None or not pi_task_id:
            raise InvalidInputError("Pi requires a routed dispatch")
        if allow_symlinks or allow_submodules or max_turns > 30:
            raise InvalidInputError("Invalid Pi execution limits")
        timeout_sec = timeout_sec or 300
    prompt = build_worker_prompt(
        task, mode=mode, owned_paths=owned_paths, locked_test_paths=locked_test_paths
    )
    if job_id is None:
        job_id = uuid.uuid4().hex
    if validate_repo_rel_path(job_id) != job_id or "/" in job_id:
        raise InvalidInputError("Job ID must be a single directory name")

    # Resolve the report destination before creating a worktree so missing binaries leave no job.
    category = "worktree_jobs" if mode == "implement" else "worker_reviews"
    job_dir = (state_dir / category / job_id).resolve()
    spec = build_worker_command(
        provider,
        mode=mode,
        prompt=prompt,
        report_path=job_dir / "report.txt",
        model=model,
        effort=effort,
        gate_cmd=gate_cmd,
        max_turns=max_turns,
        timeout_sec=timeout_sec,
    )
    executable = shutil.which(spec.argv[0])
    if executable is None:
        raise InvalidInputError(f"Worker executable not found on PATH: {spec.argv[0]}")
    # Pin the validated binary across the cwd change and prevent fallback to another PATH entry.
    executable = str(Path(executable).absolute())

    worktree_path = None
    if mode == "implement":
        job_dir, policy = create_worktree_job(
            repo_root,
            state_dir,
            owned_paths,
            locked_test_paths,
            allow_symlinks=allow_symlinks,
            allow_submodules=allow_submodules,
            strict_ignored=strict_ignored,
            strict_suppressions=strict_suppressions,
            job_id=job_id,
        )
        base_head = policy.base_head
        worktree_path = policy.worktree_path
        cwd = Path(worktree_path)
    else:
        cwd = Path(_revision(repo_root, "--show-toplevel")).resolve()
        base_head = _head(cwd)
        if job_dir.is_relative_to(cwd):
            raise InvalidInputError("Worker review must be outside the repository")
        try:
            job_dir.mkdir(mode=0o700, parents=True)
        except OSError as exc:
            raise InvalidInputError(f"Cannot create worker review: {exc}") from exc

    logs = job_dir / "logs"
    logs.mkdir(mode=0o700)
    stdout_log = logs / "stdout.log"
    stderr_log = logs / "stderr.log"
    diagnostics: dict[str, object] | None = None
    if provider == "pi":
        if pi_config is None:
            raise InvalidInputError("Missing Pi configuration")
        spec = replace(spec, env={"PATH": "/usr/bin:/bin", "HOME": str(job_dir), "LEGION_WORKER_ACTIVE": "1"})
        options, error = pi_policy.prepare(
            config=pi_config,
            privacy=pi_privacy,
            model_id=model or "",
            cwd=cwd,
            job_dir=job_dir,
            state_dir=state_dir,
            task=prompt,
            task_id=pi_task_id or "",
            owned=owned_paths,
            locked=locked_test_paths,
            readable=read_paths,
            mode=mode,
            gate=gate_cmd,
            turns=max_turns,
        )
        if error:
            diagnostics = {"error": error, "model": model, "provider": "openrouter", "task_id": pi_task_id}
        else:
            spec = replace(spec, stdin_text=json.dumps(options))
    if diagnostics is not None:
        stdout_log.write_text("")
        stderr_log.write_text("")
        execution = ExecRunResult(1, False, None, 0.0)
    else:
        execution = _execute(
            spec,
            executable,
            cwd,
            stdout_log,
            stderr_log,
            timeout_sec,
            heartbeat_interval_sec=heartbeat_interval_sec,
            on_heartbeat=on_heartbeat,
        )
    stdout_text = stdout_log.read_text(encoding="utf-8", errors="replace") if stdout_log.exists() else ""
    parsed = parse_worker_output(provider, stdout_text)
    if provider == "pi" and diagnostics is None:
        diagnostics = parsed.diagnostics
        if execution.timed_out:
            diagnostics = {
                "error": "timeout",
                "model": model,
                "provider": "openrouter",
                "task_id": pi_task_id,
            }
        elif not diagnostics or (not diagnostics.get("error") and not spec.report_path.is_file()):
            diagnostics = {"error": "invalid_result"}
        if diagnostics.get("error") and execution.exit_code == 0:
            execution = replace(execution, exit_code=1)
    if parsed.usage is not None:
        (job_dir / "usage.json").write_text(
            json.dumps(parsed.usage.to_dict(), indent=2) + "\n",
            encoding="utf-8",
        )
    if provider not in ("codex", "pi") and (
        not spec.report_path.exists() or not spec.report_path.stat().st_size
    ):
        if parsed.report_text is not None:
            spec.report_path.write_text(parsed.report_text, encoding="utf-8")
        else:
            shutil.copyfile(stdout_log, spec.report_path)
    check_result = None
    if mode == "implement":
        if execution.spawn_error is not None:
            effective_exit: int | None = 127
        elif execution.timed_out and execution.exit_code in (None, 0):
            effective_exit = 124
        else:
            effective_exit = execution.exit_code
        if effective_exit is not None:
            (job_dir / "meta" / "exit").write_text(f"{effective_exit}\n", encoding="utf-8")
        check_result = check_worktree(job_dir, worker_exit_code=effective_exit)
    return WorkerRunResult(
        job_id=job_id,
        job_dir=str(job_dir),
        provider=provider,
        mode=mode,
        base_head=base_head,
        worktree_path=worktree_path,
        exit_code=execution.exit_code,
        timed_out=execution.timed_out,
        spawn_error=execution.spawn_error,
        duration_sec=execution.duration_sec,
        report_path=str(spec.report_path),
        stdout_log=str(stdout_log),
        stderr_log=str(stderr_log),
        check_result=check_result,
        usage=parsed.usage,
        diagnostics=diagnostics,
    )
