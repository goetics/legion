"""Execute a worker in a guarded worktree or review the source repository."""

import json
import math
import os
import shutil
import subprocess
import time
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from legion.config import LegionConfig
from legion.domain.errors import InvalidInputError
from legion.domain.models import Privacy
from legion.exec.runner import Cancellation, ExecRunResult, StartupInterruptedError, run_subprocess
from legion.worker import pi_policy, pi_review, pi_runtime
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
    interrupted_signal: int | None = None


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
    cancellation: Cancellation | None = None,
) -> ExecRunResult:
    with stdout_log.open("wb") as stdout, stderr_log.open("wb") as stderr:
        return run_subprocess(
            spec.argv,
            executable=executable,
            cwd=cwd,
            env=spec.env if spec.provider == "pi" else {**os.environ, **spec.env},
            input_data=spec.stdin_text.encode() if spec.stdin_text is not None else None,
            close_stdin=True,
            stdout=stdout,
            stderr=subprocess.DEVNULL if spec.provider == "pi" else stderr,
            timeout_sec=timeout_sec,
            kill_grace_sec=1.0,
            heartbeat_interval_sec=heartbeat_interval_sec,
            on_heartbeat=on_heartbeat,
            cancellation=cancellation,
        )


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
    pi_binding: dict[str, object] | None = None,
    pi_dispatch_id: str | None = None,
    pi_claim: Callable[[], None] | None = None,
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
    cancellation: Cancellation | None = None,
) -> WorkerRunResult:
    started = time.monotonic()
    markers = ("LEGION_WORKER_ACTIVE", "GEMINI_CODEX_WORKER", "LEGION_AGY_WORKER")
    if any(os.environ.get(key) == "1" for key in markers):
        raise InvalidInputError("Nested worker execution refused")
    if timeout_sec is not None and (not math.isfinite(timeout_sec) or timeout_sec <= 0):
        raise InvalidInputError("timeout_sec must be positive and finite")
    if max_turns < 1:
        raise InvalidInputError("max_turns must be at least 1")
    if provider == "pi":
        if pi_config is None or not pi_task_id or not pi_dispatch_id or not pi_binding or not pi_claim:
            raise InvalidInputError("Pi requires a routed dispatch")
        if allow_symlinks or allow_submodules or max_turns > 30:
            raise InvalidInputError("Invalid Pi execution limits")
        timeout_sec = timeout_sec or 300
        prompt_suffix = pi_review.review_prompt(pi_binding, pi_dispatch_id) if mode == "review" else ""
    else:
        prompt_suffix = ""
    prompt = build_worker_prompt(
        task, mode=mode, owned_paths=owned_paths, locked_test_paths=locked_test_paths
    )
    prompt += prompt_suffix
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
    executable = pi_runtime.executable("node", repo_root) if provider == "pi" else shutil.which(spec.argv[0])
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
        if pi_config is None or not pi_binding or not pi_dispatch_id or not pi_claim or timeout_sec is None:
            raise InvalidInputError("Missing Pi configuration")
        spec = replace(spec, env={"PATH": "/usr/bin:/bin", "HOME": str(job_dir), "LEGION_WORKER_ACTIVE": "1"})
        if cancellation is None:
            cancellation = Cancellation()
        try:
            with cancellation.preflight():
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
        except StartupInterruptedError:
            error = "cancelled"
        if not error:
            timeout_sec -= time.monotonic() - started
            if timeout_sec <= 0:
                error = "timeout"
        if error:
            if error == "cancelled":
                pi_claim()
            diagnostics = {
                "preflight": error != "cancelled",
                "error": error,
                "model": model,
                "provider": pi_policy.resolve_model(model or "").provider,
                "task_id": pi_task_id,
            }
        else:
            options["report"] = str(job_dir / "pending-report.txt")
            options["dispatchId"] = pi_dispatch_id
            options["deadline"] = time.time_ns() // 1_000_000 + int(timeout_sec * 1000)
            if mode == "review":
                options["candidate"] = pi_binding["candidate"]
            pi_claim()
            spec = replace(spec, stdin_text=json.dumps(options))
    if diagnostics is not None:
        stdout_log.write_text("")
        stderr_log.write_text("")
        sig = cancellation.signum if cancellation else None
        execution = ExecRunResult(-sig if sig else 1, False, sig, 0.0)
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
            cancellation=cancellation,
        )
    stdout_text = stdout_log.read_text(encoding="utf-8", errors="replace") if stdout_log.exists() else ""
    parsed = parse_worker_output(provider, stdout_text)
    if provider == "pi" and diagnostics is None:
        diagnostics = parsed.diagnostics
        staged = job_dir / "pending-report.txt"
        if execution.interrupted_signal is not None:
            diagnostics = {**(diagnostics or {}), "error": "cancelled"}
        elif execution.timed_out:
            diagnostics = {
                "error": "timeout",
                "model": model,
                "provider": pi_policy.resolve_model(model or "").provider,
                "task_id": pi_task_id,
            }
        elif not diagnostics or (not diagnostics.get("error") and not staged.is_file()):
            diagnostics = {"error": "invalid_result"}
        if not diagnostics.get("error") and execution.exit_code == 0:
            if (
                not pi_binding
                or not pi_dispatch_id
                or not parsed.usage
                or (
                    diagnostics.get("model") != pi_binding["model"]
                    or diagnostics.get("provider") != pi_binding["provider"]
                    or diagnostics.get("endpoint") != pi_binding["endpoint"]
                    or diagnostics.get("dispatch_id") != pi_dispatch_id
                    or parsed.usage.cost_usd != 0
                    or not parsed.usage.input_tokens
                    or not parsed.usage.output_tokens
                )
            ):
                diagnostics["error"] = "invalid_result"
            elif mode == "review":
                try:
                    if pi_review.inputs(cwd, read_paths, review=True) != pi_binding["candidate"]:
                        diagnostics["error"] = "candidate_changed"
                    else:
                        pi_review.validate_report(staged, pi_binding, pi_dispatch_id, diagnostics)
                except (ValueError, TypeError, OSError, InvalidInputError, KeyError, RecursionError):
                    diagnostics["error"] = "invalid_review"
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
        interrupted_signal=execution.interrupted_signal,
    )


def finalize_worker(result: WorkerRunResult, cancellation: Cancellation) -> WorkerRunResult:
    """Publish only a verified result and reconcile signals received during publication."""
    report = Path(result.report_path)
    staged = report.with_name("pending-report.txt")
    published = False
    if result.provider == "pi" and result.diagnostics and cancellation.signum is None:
        error = result.diagnostics.get("error")
        approved = (
            result.exit_code == 0 and not error and (result.check_result is None or result.check_result.ok)
        )
        if (
            (approved or (result.mode == "implement" and error == "task_conflict"))
            and staged.is_file()
            and cancellation.signum is None
        ):
            staged.rename(report)
            published = True
    sig = cancellation.signum
    if sig is None or result.interrupted_signal == sig:
        return result
    if published:
        report.rename(staged)
    check = result.check_result
    if result.mode == "implement":
        job_dir = Path(result.job_dir)
        (job_dir / "meta" / "exit").write_text(f"{-sig}\n", encoding="utf-8")
        check = check_worktree(job_dir, worker_exit_code=-sig)
    return replace(
        result,
        exit_code=-sig,
        interrupted_signal=sig,
        check_result=check,
        diagnostics={**(result.diagnostics or {}), "error": "cancelled"},
    )
