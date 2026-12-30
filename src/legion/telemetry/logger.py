"""Lock-free single-write O_APPEND JSONL telemetry logger."""

from __future__ import annotations

import contextlib
import json
import os
from pathlib import Path
from typing import Any

from legion.domain.errors import InvalidInputError, StorageError
from legion.domain.models import AttemptEvent, QuotaSnapshotEvent, TaskEvent

MAX_RECORD_BYTES = 3840


def _encode_record(record: dict[str, Any]) -> bytes:
    return (json.dumps(record, separators=(",", ":"), ensure_ascii=False) + "\n").encode("utf-8")


def serialize_bounded_record(record: dict[str, Any], *, max_bytes: int = MAX_RECORD_BYTES) -> bytes:
    encoded = _encode_record(record)
    if len(encoded) <= max_bytes:
        return encoded

    notes = record.get("notes")
    if isinstance(notes, str) and notes:
        base = dict(record)
        base["notes"] = ""
        if len(_encode_record(base)) > max_bytes:
            raise InvalidInputError(
                f"Mandatory telemetry fields exceed {max_bytes}-byte single-write safety limit"
            )

        # Binary search max character prefix of notes that fits within max_bytes.
        lo = 0
        hi = len(notes)
        best = ""
        while lo <= hi:
            mid = (lo + hi) // 2
            candidate = notes[:mid] + ("..." if mid < len(notes) else "")
            base["notes"] = candidate
            if len(_encode_record(base)) <= max_bytes:
                best = candidate
                lo = mid + 1
            else:
                hi = mid - 1
        base["notes"] = best
        return _encode_record(base)

    raise InvalidInputError(
        f"Telemetry record ({len(encoded)} bytes) exceeds {max_bytes}-byte single-write safety limit"
    )


class TelemetryLogger:
    def __init__(self, telemetry_dir: Path, *, max_record_bytes: int = MAX_RECORD_BYTES) -> None:
        self._dir = telemetry_dir
        self._max_record_bytes = max_record_bytes

    @property
    def tasks_path(self) -> Path:
        return self._dir / "tasks.jsonl"

    @property
    def attempts_path(self) -> Path:
        return self._dir / "attempts.jsonl"

    @property
    def quota_snapshots_path(self) -> Path:
        return self._dir / "quota_snapshots.jsonl"

    @property
    def worktrees_path(self) -> Path:
        return self._dir / "worktrees.jsonl"

    @property
    def runs_path(self) -> Path:
        return self._dir / "runs.jsonl"

    def _append_bytes(self, path: Path, payload: bytes) -> None:
        try:
            self._dir.mkdir(parents=True, exist_ok=True)
            fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
        except OSError as exc:
            raise StorageError(f"Failed opening telemetry log {path}: {exc}") from exc

        try:
            written = os.write(fd, payload)
        except OSError as exc:
            raise StorageError(f"Failed appending to telemetry log {path}: {exc}") from exc
        finally:
            with contextlib.suppress(OSError):
                os.close(fd)

        if written != len(payload):
            raise StorageError(
                f"Short write appending to telemetry log {path}: wrote {written} of {len(payload)} bytes"
            )

    def append_quota_snapshot(self, event: QuotaSnapshotEvent) -> Path:
        payload = serialize_bounded_record(event.to_record(), max_bytes=self._max_record_bytes)
        self._append_bytes(self.quota_snapshots_path, payload)
        return self.quota_snapshots_path

    def prepare_attempt(self, event: AttemptEvent) -> bytes:
        return serialize_bounded_record(event.to_record(), max_bytes=self._max_record_bytes)

    def append_attempt_bytes(self, payload: bytes) -> Path:
        self._append_bytes(self.attempts_path, payload)
        return self.attempts_path

    def append_attempt(self, event: AttemptEvent) -> Path:
        payload = self.prepare_attempt(event)
        self._append_bytes(self.attempts_path, payload)
        return self.attempts_path

    def append_task(self, event: TaskEvent) -> Path:
        payload = serialize_bounded_record(event.to_record(), max_bytes=self._max_record_bytes)
        self._append_bytes(self.tasks_path, payload)
        return self.tasks_path

    def append_worktree_event(self, record: dict[str, Any]) -> Path:
        payload = serialize_bounded_record(record, max_bytes=self._max_record_bytes)
        self._append_bytes(self.worktrees_path, payload)
        return self.worktrees_path

    def append_run_event(self, record: dict[str, Any]) -> Path:
        payload = serialize_bounded_record(record, max_bytes=self._max_record_bytes)
        self._append_bytes(self.runs_path, payload)
        return self.runs_path
