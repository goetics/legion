"""Google Antigravity quota poller (`agy usage --json`)."""

from __future__ import annotations

import contextlib
import json
import os
import signal
import subprocess
from datetime import datetime
from typing import Any

from legion.domain.errors import InvalidInputError, QuotaParseError, QuotaPollError
from legion.domain.models import (
    BPS_SCALE,
    Clock,
    ProviderQuotaSnapshot,
    QuotaProvider,
    QuotaStatus,
    SystemClock,
    fraction_to_bps,
    parse_utc,
)

_MAX_STDERR_CHARS = 512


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


def parse_agy_usage(
    raw_stdout: str,
    *,
    poll_started_at_utc: datetime,
    polled_at_utc: datetime,
) -> ProviderQuotaSnapshot:
    try:
        payload = json.loads(raw_stdout)
    except json.JSONDecodeError as exc:
        raise QuotaParseError(f"agy returned invalid JSON: {exc}") from exc

    if not isinstance(payload, dict):
        raise QuotaParseError("agy output root must be a JSON object")
    if payload.get("status") != "SUCCESS":
        raise QuotaParseError(f"agy usage status was not SUCCESS: {payload.get('status')!r}")

    command = payload.get("command")
    data = command.get("data") if isinstance(command, dict) else None
    groups = data.get("groups") if isinstance(data, dict) else None
    if not isinstance(groups, list):
        raise QuotaParseError("agy usage missing command.data.groups list")

    gemini_group: dict[str, Any] | None = None
    for grp in groups:
        if not isinstance(grp, dict):
            continue
        buckets = grp.get("buckets")
        if grp.get("name") == "Gemini Models" or (
            isinstance(buckets, list)
            and any(
                isinstance(b, dict)
                and isinstance(b.get("id"), str)
                and b["id"] in {"gemini-weekly", "gemini-5h"}
                for b in buckets
            )
        ):
            gemini_group = grp
            break

    if gemini_group is None:
        raise QuotaParseError("agy usage missing 'Gemini Models' quota group")

    buckets = gemini_group.get("buckets")
    if not isinstance(buckets, list):
        raise QuotaParseError("agy 'Gemini Models' group missing buckets list")

    weekly_bucket: dict[str, Any] | None = None
    five_h_bucket: dict[str, Any] | None = None
    for bucket in buckets:
        if not isinstance(bucket, dict):
            continue
        bid = bucket.get("id")
        window = bucket.get("window")
        bid_str = bid if isinstance(bid, str) else None
        win_str = window if isinstance(window, str) else None
        if bid_str == "gemini-weekly" or (weekly_bucket is None and win_str == "weekly"):
            weekly_bucket = bucket
        elif bid_str == "gemini-5h" or (five_h_bucket is None and win_str == "5h"):
            five_h_bucket = bucket

    if weekly_bucket is None or five_h_bucket is None:
        raise QuotaParseError("agy usage missing required gemini weekly or 5h bucket")

    try:
        wk_rem_bps = fraction_to_bps(
            weekly_bucket["remaining_fraction"], field_name="weekly.remaining_fraction"
        )
        h5_rem_bps = fraction_to_bps(five_h_bucket["remaining_fraction"], field_name="5h.remaining_fraction")
    except (KeyError, InvalidInputError) as exc:
        raise QuotaParseError(f"agy usage invalid remaining_fraction: {exc}") from exc

    reset_wk_raw = weekly_bucket.get("reset_time")
    reset_5h_raw = five_h_bucket.get("reset_time")
    try:
        reset_wk_at = (
            parse_utc(reset_wk_raw) if isinstance(reset_wk_raw, str) and reset_wk_raw.strip() else None
        )
        reset_5h_at = (
            parse_utc(reset_5h_raw) if isinstance(reset_5h_raw, str) and reset_5h_raw.strip() else None
        )
    except InvalidInputError as exc:
        raise QuotaParseError(f"agy usage invalid reset_time: {exc}") from exc

    return ProviderQuotaSnapshot(
        provider=QuotaProvider.GOOGLE,
        status=QuotaStatus.FRESH,
        poll_started_at_utc=poll_started_at_utc,
        polled_at_utc=polled_at_utc,
        used_5h_bps=BPS_SCALE - h5_rem_bps,
        reset_5h_at_utc=reset_5h_at,
        used_wk_bps=BPS_SCALE - wk_rem_bps,
        reset_wk_at_utc=reset_wk_at,
        consecutive_failures=0,
        stale=False,
        source_age_sec=0.0,
        error=None,
    )


class AgyPoller:
    def __init__(
        self,
        *,
        cmd: tuple[str, ...] = ("agy", "usage", "--json"),
        timeout_sec: float = 5.0,
        clock: Clock | None = None,
    ) -> None:
        self._cmd = cmd
        self._timeout_sec = timeout_sec
        self._clock: Clock = clock or SystemClock()

    def poll(self, poll_started_at_utc: datetime) -> ProviderQuotaSnapshot:
        try:
            proc = subprocess.Popen(
                list(self._cmd),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                start_new_session=True,
            )
        except OSError as exc:
            raise QuotaPollError(f"Failed to spawn agy command {self._cmd[0]!r}: {exc}") from exc

        try:
            stdout_b, stderr_b = proc.communicate(timeout=self._timeout_sec)
        except subprocess.TimeoutExpired as exc:
            raise QuotaPollError(f"agy usage timed out after {self._timeout_sec:.1f}s") from exc
        finally:
            for stream in (proc.stdout, proc.stderr):
                if stream is not None:
                    with contextlib.suppress(OSError):
                        stream.close()
            _reap_process_group(proc)

        if proc.returncode != 0:
            err_tail = stderr_b.decode("utf-8", errors="replace").strip()[:_MAX_STDERR_CHARS]
            raise QuotaPollError(f"agy usage exited with code {proc.returncode}: {err_tail}")

        polled_at_utc = self._clock.now_utc()
        return parse_agy_usage(
            stdout_b.decode("utf-8", errors="replace"),
            poll_started_at_utc=poll_started_at_utc,
            polled_at_utc=polled_at_utc,
        )
