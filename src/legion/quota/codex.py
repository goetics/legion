"""OpenAI Codex quota poller (`codex app-server` stdio JSON-RPC)."""

from __future__ import annotations

import contextlib
import json
import os
import selectors
import signal
import subprocess
from datetime import UTC, datetime
from typing import Any

from legion.domain.errors import InvalidInputError, QuotaParseError, QuotaPollError
from legion.domain.models import (
    Clock,
    ProviderQuotaSnapshot,
    QuotaProvider,
    QuotaStatus,
    SystemClock,
    percent_to_bps,
)

_MAX_STDOUT_BUFFER_BYTES = 2 * 1024 * 1024
_MAX_STDERR_BUFFER_BYTES = 64 * 1024
_WEEKLY_WINDOW_MINS = 10080  # Exact 7-day window (7 * 24 * 60)


def _reap_process_group(proc: subprocess.Popen[bytes]) -> None:
    with contextlib.suppress(ProcessLookupError):
        os.killpg(proc.pid, signal.SIGTERM)
    try:
        proc.wait(timeout=1.0)
    except subprocess.TimeoutExpired:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)
        proc.wait(timeout=2.0)
    # Ensure any surviving process-group members are terminated even if leader exited first.
    with contextlib.suppress(ProcessLookupError):
        os.killpg(proc.pid, signal.SIGKILL)


def _is_weekly_bucket(bucket: Any) -> bool:
    if not isinstance(bucket, dict):
        return False
    window_mins = bucket.get("windowDurationMins")
    if isinstance(window_mins, bool) or not isinstance(window_mins, (int, float)):
        return False
    return window_mins == _WEEKLY_WINDOW_MINS


def parse_codex_ratelimits(
    response: dict[str, Any],
    *,
    poll_started_at_utc: datetime,
    polled_at_utc: datetime,
) -> ProviderQuotaSnapshot:
    if "error" in response and response["error"] is not None:
        raise QuotaPollError(f"codex app-server returned JSON-RPC error: {response['error']!r}")

    result = response.get("result")
    if not isinstance(result, dict):
        raise QuotaParseError("codex rateLimits response missing result object")

    rate_limits = result.get("rateLimits")
    if not isinstance(rate_limits, dict):
        raise QuotaParseError("codex rateLimits response missing result.rateLimits object")

    secondary = rate_limits.get("secondary")
    primary = rate_limits.get("primary")

    sec_weekly = _is_weekly_bucket(secondary)
    pri_weekly = _is_weekly_bucket(primary)
    if sec_weekly and pri_weekly:
        raise QuotaParseError("codex rateLimits is ambiguous: both primary and secondary are weekly buckets")

    weekly_bucket: dict[str, Any] | None = None
    if sec_weekly:
        weekly_bucket = secondary
    elif pri_weekly:
        weekly_bucket = primary

    if weekly_bucket is None:
        raise QuotaParseError("codex rateLimits contains no recognized weekly (10080m) bucket")

    try:
        used_wk_bps = percent_to_bps(weekly_bucket["usedPercent"], field_name="codex.usedPercent")
    except (KeyError, InvalidInputError) as exc:
        raise QuotaParseError(f"codex rateLimits invalid usedPercent: {exc}") from exc

    resets_at_raw = weekly_bucket.get("resetsAt")
    reset_wk_at: datetime | None = None
    if resets_at_raw is not None:
        if isinstance(resets_at_raw, bool) or not isinstance(resets_at_raw, (int, float)):
            raise QuotaParseError(f"codex rateLimits invalid resetsAt: {resets_at_raw!r}")
        try:
            reset_wk_at = datetime.fromtimestamp(float(resets_at_raw), tz=UTC)
        except (OverflowError, OSError, ValueError) as exc:
            raise QuotaParseError(f"codex rateLimits out-of-range resetsAt: {exc}") from exc

    plan_type = rate_limits.get("planType")
    plan_str = plan_type if isinstance(plan_type, str) else None

    return ProviderQuotaSnapshot(
        provider=QuotaProvider.OPENAI,
        status=QuotaStatus.FRESH,
        poll_started_at_utc=poll_started_at_utc,
        polled_at_utc=polled_at_utc,
        used_5h_bps=None,
        reset_5h_at_utc=None,
        used_wk_bps=used_wk_bps,
        reset_wk_at_utc=reset_wk_at,
        consecutive_failures=0,
        stale=False,
        source_age_sec=0.0,
        error=None,
        plan_type=plan_str,
    )


class CodexPoller:
    def __init__(
        self,
        *,
        cmd: tuple[str, ...] = ("codex", "app-server"),
        init_timeout_sec: float = 8.0,
        read_timeout_sec: float = 3.0,
        clock: Clock | None = None,
    ) -> None:
        self._cmd = cmd
        self._init_timeout_sec = init_timeout_sec
        self._read_timeout_sec = read_timeout_sec
        self._clock: Clock = clock or SystemClock()

    def _send_json(self, proc: subprocess.Popen[bytes], payload: dict[str, Any]) -> None:
        if proc.stdin is None:
            raise QuotaPollError("codex app-server stdin is closed")
        line = (json.dumps(payload, separators=(",", ":")) + "\n").encode("utf-8")
        try:
            proc.stdin.write(line)
            proc.stdin.flush()
        except OSError as exc:
            raise QuotaPollError(f"Failed writing JSON-RPC message to codex app-server: {exc}") from exc

    def _read_rpc_response(
        self,
        *,
        sel: selectors.BaseSelector,
        stdout_buf: bytearray,
        stderr_buf: bytearray,
        target_id: int,
        timeout_sec: float,
        stage: str,
    ) -> dict[str, Any]:
        deadline = self._clock.monotonic() + timeout_sec

        while True:
            remaining = deadline - self._clock.monotonic()
            if remaining <= 0:
                err_tail = bytes(stderr_buf[-512:]).decode("utf-8", errors="replace").strip()
                suffix = f" (stderr: {err_tail})" if err_tail else ""
                raise QuotaPollError(
                    f"codex app-server timed out during {stage} after {timeout_sec:.1f}s{suffix}"
                )

            # Consume any already-buffered complete lines while within deadline.
            while b"\n" in stdout_buf:
                if self._clock.monotonic() >= deadline:
                    raise QuotaPollError(
                        f"codex app-server timed out during {stage} after {timeout_sec:.1f}s"
                    )
                idx = stdout_buf.index(b"\n")
                raw_line = bytes(stdout_buf[:idx]).decode("utf-8", errors="replace").strip()
                del stdout_buf[: idx + 1]
                if not raw_line:
                    continue
                try:
                    msg = json.loads(raw_line)
                except json.JSONDecodeError as exc:
                    raise QuotaParseError(f"codex app-server emitted non-JSON line: {exc}") from exc
                if not isinstance(msg, dict):
                    raise QuotaParseError("codex app-server emitted non-object JSON frame")
                if (
                    "method" not in msg
                    and type(msg.get("id")) is int
                    and msg.get("id") == target_id
                    and ("result" in msg or "error" in msg)
                ):
                    return msg

            events = sel.select(timeout=min(0.1, remaining))
            if not events:
                continue

            for key, _ in events:
                fd = key.fd
                try:
                    chunk = os.read(fd, 8192)
                except BlockingIOError:
                    continue
                except OSError as exc:
                    raise QuotaPollError(f"Error reading codex app-server {key.data}: {exc}") from exc

                if not chunk:
                    sel.unregister(key.fileobj)
                    if key.data == "stdout":
                        err_tail = bytes(stderr_buf[-512:]).decode("utf-8", errors="replace").strip()
                        raise QuotaPollError(
                            f"codex app-server closed stdout before {stage} response"
                            + (f" (stderr: {err_tail})" if err_tail else "")
                        )
                    continue

                if key.data == "stderr":
                    stderr_buf.extend(chunk)
                    if len(stderr_buf) > _MAX_STDERR_BUFFER_BYTES:
                        del stderr_buf[: len(stderr_buf) - _MAX_STDERR_BUFFER_BYTES]
                else:
                    stdout_buf.extend(chunk)
                    if len(stdout_buf) > _MAX_STDOUT_BUFFER_BYTES:
                        raise QuotaParseError("codex app-server stdout frame exceeded 2 MiB safety limit")

    def poll(self, poll_started_at_utc: datetime) -> ProviderQuotaSnapshot:
        try:
            proc = subprocess.Popen(
                list(self._cmd),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                start_new_session=True,
            )
        except OSError as exc:
            raise QuotaPollError(f"Failed to spawn codex command {self._cmd[0]!r}: {exc}") from exc

        sel: selectors.BaseSelector | None = None
        stdout_buf = bytearray()
        stderr_buf = bytearray()

        try:
            if proc.stdin is None or proc.stdout is None or proc.stderr is None:
                raise QuotaPollError("codex app-server stdio pipes were not created")

            os.set_blocking(proc.stdout.fileno(), False)
            os.set_blocking(proc.stderr.fileno(), False)

            sel = selectors.DefaultSelector()
            sel.register(proc.stdout, selectors.EVENT_READ, "stdout")
            sel.register(proc.stderr, selectors.EVENT_READ, "stderr")

            self._send_json(
                proc,
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {
                        "clientInfo": {"name": "legion", "version": "0.1.0"},
                        "capabilities": {},
                    },
                },
            )
            init_resp = self._read_rpc_response(
                sel=sel,
                stdout_buf=stdout_buf,
                stderr_buf=stderr_buf,
                target_id=1,
                timeout_sec=self._init_timeout_sec,
                stage="initialize",
            )
            if "error" in init_resp and init_resp["error"] is not None:
                raise QuotaPollError(f"codex initialize error: {str(init_resp['error'])[:256]}")
            if not isinstance(init_resp.get("result"), dict):
                raise QuotaParseError("codex initialize response missing result object")

            self._send_json(proc, {"jsonrpc": "2.0", "method": "initialized", "params": {}})
            self._send_json(
                proc, {"jsonrpc": "2.0", "id": 2, "method": "account/rateLimits/read", "params": {}}
            )

            rl_resp = self._read_rpc_response(
                sel=sel,
                stdout_buf=stdout_buf,
                stderr_buf=stderr_buf,
                target_id=2,
                timeout_sec=self._read_timeout_sec,
                stage="account/rateLimits/read",
            )
            polled_at_utc = self._clock.now_utc()
            return parse_codex_ratelimits(
                rl_resp,
                poll_started_at_utc=poll_started_at_utc,
                polled_at_utc=polled_at_utc,
            )
        finally:
            if sel is not None:
                with contextlib.suppress(OSError):
                    sel.close()
            for stream in (proc.stdin, proc.stdout, proc.stderr):
                if stream is not None:
                    with contextlib.suppress(OSError):
                        stream.close()
            _reap_process_group(proc)
