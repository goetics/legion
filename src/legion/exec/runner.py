"""Process-group-isolated subprocess runner with lease heartbeat and signal reaping."""

from __future__ import annotations

import contextlib
import os
import signal
import subprocess
import sys
import threading
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import IO

from legion.domain.errors import LegionError
from legion.domain.models import Clock, SystemClock


@dataclass(frozen=True)
class ExecRunResult:
    exit_code: int | None
    timed_out: bool
    interrupted_signal: int | None
    duration_sec: float
    spawn_error: str | None = None


class StartupInterruptedError(Exception):
    """Interrupt a blocking preflight without raising inside a database transaction."""


@dataclass
class Cancellation:
    signum: int | None = None
    process: subprocess.Popen[bytes] | None = None
    preparing: bool = False

    def handle(self, signum: int, _frame: object) -> None:
        if self.signum is not None:
            return
        self.signum = signum
        if self.process is not None:
            with contextlib.suppress(OSError):
                os.killpg(self.process.pid, signum)
        elif self.preparing:
            raise StartupInterruptedError

    @contextlib.contextmanager
    def preflight(self) -> Iterator[None]:
        self.preparing = True
        try:
            if self.signum is not None:
                raise StartupInterruptedError
            yield
        finally:
            self.preparing = False


@contextlib.contextmanager
def capture_signals() -> Iterator[Cancellation]:
    cancellation = Cancellation()
    if threading.current_thread() is not threading.main_thread():
        yield cancellation
        return
    previous = {sig: signal.signal(sig, cancellation.handle) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        yield cancellation
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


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
    timeout_sec: float | None = None,
    kill_grace_sec: float = 5.0,
    log_file: Path | None = None,
    stdout_to_stderr: bool = False,
    input_data: bytes | None = None,
    close_stdin: bool = False,
    env: Mapping[str, str] | None = None,
    executable: str | None = None,
    stdout: IO[bytes] | None = None,
    stderr: IO[bytes] | int | None = None,
    heartbeat_interval_sec: float | None = None,
    on_heartbeat: Callable[[], None] | None = None,
    clock: Clock | None = None,
    cancellation: Cancellation | None = None,
) -> ExecRunResult:
    """Execute a worker command in a new process group with heartbeat and signal handling."""
    active_clock: Clock = clock or SystemClock()
    start_mono = active_clock.monotonic()
    log_fh: IO[bytes] | None = None

    stack = contextlib.ExitStack()
    try:
        stdout_target: int | IO[bytes] | IO[str] | None = stdout
        stderr_target: int | IO[bytes] | IO[str] | None = stderr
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

        if cancellation is None:
            cancellation = stack.enter_context(capture_signals())
        if cancellation.signum is not None:
            return ExecRunResult(-cancellation.signum, False, cancellation.signum, 0.0)
        try:
            proc = subprocess.Popen(
                list(cmd),
                executable=executable,
                env=env,
                stdin=subprocess.PIPE
                if input_data is not None
                else subprocess.DEVNULL
                if close_stdin
                else None,
                cwd=str(cwd) if cwd is not None else None,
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

        cancellation.process = proc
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

        timed_out = False
        try:
            deadline = (start_mono + timeout_sec) if timeout_sec is not None else None
            while True:
                if cancellation.signum is not None:
                    break

                slice_timeout = 0.1
                if deadline is not None:
                    remaining = deadline - active_clock.monotonic()
                    if remaining <= 0:
                        timed_out = True
                        break
                    slice_timeout = min(slice_timeout, remaining)

                try:
                    if proc.stdin is not None:
                        proc.communicate(input=input_data, timeout=slice_timeout)
                    else:
                        proc.wait(timeout=slice_timeout)
                    break
                except subprocess.TimeoutExpired:
                    input_data = None
                    continue
        finally:
            stop_heartbeat.set()
            if hb_thread is not None:
                hb_thread.join(timeout=1.0)
            if proc.poll() is None or stdout is not None or cancellation.signum is not None:
                _reap_process_group(proc, grace_sec=kill_grace_sec)
            if proc.stdin is not None:
                proc.stdin.close()

        duration = max(0.0, active_clock.monotonic() - start_mono)
        return ExecRunResult(
            exit_code=proc.returncode if cancellation.signum is None else -cancellation.signum,
            timed_out=timed_out,
            interrupted_signal=cancellation.signum,
            duration_sec=duration,
        )
    finally:
        if cancellation is not None:
            cancellation.process = None
        stack.close()
        if log_fh is not None:
            log_fh.close()
