"""Process-group-isolated subprocess runner with lease heartbeat and signal reaping."""

from __future__ import annotations

import contextlib
import os
import signal
import subprocess
import sys
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Any

from legion.domain.errors import LegionError
from legion.domain.models import Clock, SystemClock


@dataclass(frozen=True)
class ExecRunResult:
    exit_code: int | None
    timed_out: bool
    interrupted_signal: int | None
    duration_sec: float
    spawn_error: str | None = None


def _reap_process_group(proc: subprocess.Popen[bytes], *, grace_sec: float) -> None:
    """Terminate the child process group cleanly, escalating to SIGKILL if any member survives."""
    pgid = proc.pid
    with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
        os.killpg(pgid, signal.SIGTERM)
    if proc.poll() is None:
        with contextlib.suppress(subprocess.TimeoutExpired):
            proc.wait(timeout=max(0.05, grace_sec))
    # Escalate to SIGKILL if either the direct child or any descendant in the process group survives.
    pgroup_alive = True
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        pgroup_alive = False
    except (PermissionError, OSError):
        pgroup_alive = False
    if proc.poll() is None or pgroup_alive:
        with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
            os.killpg(pgid, signal.SIGKILL)
        if proc.poll() is None:
            with contextlib.suppress(subprocess.TimeoutExpired):
                proc.wait(timeout=2.0)


def run_subprocess(
    cmd: Sequence[str],
    *,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    timeout_sec: float | None = None,
    kill_grace_sec: float = 5.0,
    log_file: Path | None = None,
    stdout_to_stderr: bool = False,
    heartbeat_interval_sec: float | None = None,
    on_heartbeat: Callable[[], None] | None = None,
    clock: Clock | None = None,
) -> ExecRunResult:
    """Execute a worker command in a new process group with heartbeat and signal handling."""
    active_clock: Clock = clock or SystemClock()
    start_mono = active_clock.monotonic()
    log_fh: IO[bytes] | None = None

    try:
        stdout_target: int | IO[bytes] | IO[str] | None = None
        stderr_target: int | IO[bytes] | IO[str] | None = None
        if log_file is not None:
            log_file.parent.mkdir(parents=True, exist_ok=True)
            log_fh = log_file.open("wb")
            stdout_target = log_fh
            stderr_target = subprocess.STDOUT
        elif stdout_to_stderr:
            try:
                sys.stderr.fileno()
                stdout_target = sys.stderr
            except (AttributeError, OSError):
                stdout_target = 2
            stderr_target = None

        try:
            proc = subprocess.Popen(
                list(cmd),
                cwd=str(cwd) if cwd is not None else None,
                env=env,
                stdout=stdout_target,
                stderr=stderr_target,
                start_new_session=True,
            )
        except OSError as exc:
            duration = max(0.0, active_clock.monotonic() - start_mono)
            return ExecRunResult(
                exit_code=None,
                timed_out=False,
                interrupted_signal=None,
                duration_sec=duration,
                spawn_error=str(exc),
            )

        interrupted: list[int | None] = [None]
        stop_heartbeat = threading.Event()
        hb_thread: threading.Thread | None = None

        if on_heartbeat is not None and heartbeat_interval_sec is not None and heartbeat_interval_sec > 0:
            hb_cb = on_heartbeat
            hb_iv = heartbeat_interval_sec

            def _heartbeat_loop() -> None:
                while not stop_heartbeat.wait(hb_iv):
                    with contextlib.suppress(LegionError, OSError):
                        hb_cb()

            hb_thread = threading.Thread(target=_heartbeat_loop, name="legion-lease-hb", daemon=True)
            hb_thread.start()

        install_signals = threading.current_thread() is threading.main_thread()
        prev_sigint: Any = None
        prev_sigterm: Any = None

        def _handle_signal(signum: int, _frame: Any) -> None:
            if interrupted[0] is None:
                interrupted[0] = signum
            with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
                os.killpg(os.getpgid(proc.pid), signum)

        if install_signals:
            prev_sigint = signal.signal(signal.SIGINT, _handle_signal)
            prev_sigterm = signal.signal(signal.SIGTERM, _handle_signal)

        timed_out = False
        try:
            deadline = (start_mono + timeout_sec) if timeout_sec is not None else None
            while True:
                if interrupted[0] is not None:
                    _reap_process_group(proc, grace_sec=kill_grace_sec)
                    break

                slice_timeout = 0.1
                if deadline is not None:
                    remaining = deadline - active_clock.monotonic()
                    if remaining <= 0:
                        timed_out = True
                        _reap_process_group(proc, grace_sec=kill_grace_sec)
                        break
                    slice_timeout = min(slice_timeout, remaining)

                try:
                    proc.wait(timeout=slice_timeout)
                    break
                except subprocess.TimeoutExpired:
                    continue
        finally:
            stop_heartbeat.set()
            if hb_thread is not None:
                hb_thread.join(timeout=1.0)
            if install_signals:
                signal.signal(signal.SIGINT, prev_sigint)
                signal.signal(signal.SIGTERM, prev_sigterm)
            if proc.poll() is None:
                _reap_process_group(proc, grace_sec=kill_grace_sec)

        duration = max(0.0, active_clock.monotonic() - start_mono)
        return ExecRunResult(
            exit_code=proc.returncode,
            timed_out=timed_out,
            interrupted_signal=interrupted[0],
            duration_sec=duration,
        )
    finally:
        if log_fh is not None:
            log_fh.close()
