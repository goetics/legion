"""Synchronous, transport-neutral LegionService facade (shared seam for CLI and future M4 MCP)."""

from __future__ import annotations

import math
import uuid
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Protocol

from legion.config import LegionConfig
from legion.domain.errors import InvalidInputError, QuotaPollError
from legion.domain.models import (
    SCHEMA_VERSION,
    AttemptEvent,
    Clock,
    LeaseState,
    ProviderQuotaSnapshot,
    QuotaProvider,
    QuotaSnapshotEvent,
    QuotaStatus,
    Sensitivity,
    SystemClock,
    TaskEvent,
    format_utc,
)
from legion.quota.agy import AgyPoller
from legion.quota.codex import CodexPoller
from legion.state.store import CoordStore
from legion.telemetry.logger import TelemetryLogger

_MAX_ERROR_DIAGNOSTIC_BYTES = 512


class QuotaPollerProtocol(Protocol):
    def poll(self, poll_started_at_utc: datetime) -> ProviderQuotaSnapshot: ...


@dataclass(frozen=True)
class QuotaResult:
    polled_at_utc: datetime
    providers: dict[QuotaProvider, ProviderQuotaSnapshot]
    released_leases: int
    warnings: tuple[str, ...] = ()

    @property
    def all_unavailable(self) -> bool:
        return bool(self.providers) and all(
            snap.status is QuotaStatus.UNAVAILABLE for snap in self.providers.values()
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "polled_at_utc": format_utc(self.polled_at_utc),
            "providers": {p.value: snap.to_dict() for p, snap in self.providers.items()},
            "released_leases": self.released_leases,
            "warnings": list(self.warnings),
        }


@dataclass(frozen=True)
class RecordResult:
    event: str
    event_id: str
    recorded_at_utc: datetime
    log_path: Path
    lease_state: LeaseState | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "event": self.event,
            "event_id": self.event_id,
            "recorded_at_utc": format_utc(self.recorded_at_utc),
            "log_path": str(self.log_path),
            "lease_state": self.lease_state.value if self.lease_state is not None else "none",
        }


def _sanitize_error_diagnostic(raw: str, max_bytes: int = _MAX_ERROR_DIAGNOSTIC_BYTES) -> str:
    cleaned = " ".join(raw.split())
    encoded = cleaned.encode("utf-8")
    if len(encoded) <= max_bytes:
        return cleaned
    # Truncate safely on UTF-8 byte boundary with "..." suffix.
    budget = max(0, max_bytes - 3)
    prefix = encoded[:budget].decode("utf-8", errors="ignore")
    return prefix + "..."


def _validate_non_empty(value: str, field_name: str) -> None:
    if not value.strip():
        raise InvalidInputError(f"{field_name} must be non-empty")


def _validate_optional_non_negative_int(value: int | None, field_name: str) -> None:
    if value is not None and value < 0:
        raise InvalidInputError(f"{field_name} must be >= 0, got {value}")


def _validate_optional_non_negative_float(value: float | None, field_name: str) -> None:
    if value is not None and (not math.isfinite(value) or value < 0.0):
        raise InvalidInputError(f"{field_name} must be a finite number >= 0, got {value}")


class LegionService:
    def __init__(
        self,
        *,
        config: LegionConfig,
        state_dir: Path,
        clock: Clock | None = None,
        agy_poller: QuotaPollerProtocol | None = None,
        codex_poller: QuotaPollerProtocol | None = None,
    ) -> None:
        self._config = config
        self._state_dir = state_dir
        self._clock: Clock = clock or SystemClock()
        self._store = CoordStore(state_dir / "state" / "coord.sqlite3")
        self._logger = TelemetryLogger(state_dir / "telemetry")
        self._pollers: dict[QuotaProvider, QuotaPollerProtocol] = {
            QuotaProvider.GOOGLE: agy_poller
            or AgyPoller(
                cmd=config.agy_cmd,
                timeout_sec=config.agy_timeout_sec,
                clock=self._clock,
            ),
            QuotaProvider.OPENAI: codex_poller
            or CodexPoller(
                cmd=config.codex_cmd,
                init_timeout_sec=config.codex_init_timeout_sec,
                read_timeout_sec=config.codex_read_timeout_sec,
                clock=self._clock,
            ),
        }

    def get_quota(
        self,
        *,
        providers: tuple[QuotaProvider, ...] = (QuotaProvider.GOOGLE, QuotaProvider.OPENAI),
        sensitivity: Sensitivity | str = Sensitivity.IN_HOUSE,
        refresh: bool = False,
    ) -> QuotaResult:
        try:
            norm_sensitivity = Sensitivity(sensitivity)
        except ValueError as exc:
            raise InvalidInputError(f"Invalid sensitivity tier: {sensitivity!r}") from exc

        now = self._clock.now_utc()
        if norm_sensitivity is Sensitivity.LOCAL_ONLY:
            return QuotaResult(
                polled_at_utc=now,
                providers={},
                released_leases=0,
                warnings=("LOCAL_ONLY_EGRESS: cloud quota polling skipped",),
            )

        results: dict[QuotaProvider, ProviderQuotaSnapshot] = {}
        warnings: list[str] = []
        total_released = 0

        for provider in providers:
            cache_view = self._store.get_provider_cache(
                provider,
                now_utc=now,
                cache_ttl_sec=self._config.cache_ttl_sec,
                max_stale_sec=self._config.max_stale_sec,
            )

            if not refresh and cache_view.is_fresh and cache_view.snapshot is not None:
                results[provider] = cache_view.snapshot
                continue

            if not refresh and cache_view.circuit_open and cache_view.snapshot is not None:
                results[provider] = cache_view.snapshot
                warnings.append(f"{provider.value}: circuit open; returning cached/degraded state")
                continue

            poll_started = self._clock.now_utc()
            poller = self._pollers[provider]
            try:
                live_snap = poller.poll(poll_started)
            except QuotaPollError as exc:
                fail_now = self._clock.now_utc()
                bounded_err = _sanitize_error_diagnostic(str(exc))
                fallback = self._store.record_poll_failure(
                    provider,
                    poll_started_at_utc=poll_started,
                    now_utc=fail_now,
                    error_msg=bounded_err,
                    failure_threshold=self._config.circuit_failure_threshold,
                    cooldown_sec=self._config.circuit_cooldown_sec,
                    cache_ttl_sec=self._config.cache_ttl_sec,
                    max_stale_sec=self._config.max_stale_sec,
                )
                self._logger.append_quota_snapshot(
                    QuotaSnapshotEvent(
                        event_id=str(uuid.uuid4()),
                        recorded_at_utc=fail_now,
                        snapshot=fallback,
                    )
                )
                results[provider] = fallback
                warnings.append(f"{provider.value}: poll failed ({bounded_err})")
                continue

            persisted, released = self._store.record_poll_success(
                live_snap,
                accounting_lag_sec=self._config.accounting_lag_sec,
                cache_ttl_sec=self._config.cache_ttl_sec,
                max_stale_sec=self._config.max_stale_sec,
            )
            total_released += released
            self._logger.append_quota_snapshot(
                QuotaSnapshotEvent(
                    event_id=str(uuid.uuid4()),
                    recorded_at_utc=self._clock.now_utc(),
                    snapshot=persisted,
                )
            )
            results[provider] = persisted

        return QuotaResult(
            polled_at_utc=self._clock.now_utc(),
            providers=results,
            released_leases=total_released,
            warnings=tuple(warnings),
        )

    def record_attempt(self, event: AttemptEvent) -> RecordResult:
        _validate_non_empty(event.event_id, "event_id")
        _validate_non_empty(event.campaign_id, "campaign_id")
        _validate_non_empty(event.task_id, "task_id")
        _validate_non_empty(event.attempt_id, "attempt_id")
        _validate_non_empty(event.model, "model")
        _validate_optional_non_negative_int(event.input_tokens, "input_tokens")
        _validate_optional_non_negative_int(event.cached_input_tokens, "cached_input_tokens")
        _validate_optional_non_negative_int(event.output_tokens, "output_tokens")
        _validate_optional_non_negative_int(event.reasoning_tokens, "reasoning_tokens")
        _validate_optional_non_negative_int(event.total_tokens, "total_tokens")
        _validate_optional_non_negative_float(event.duration_sec, "duration_sec")
        _validate_optional_non_negative_float(event.cost_usd, "cost_usd")

        # Validate & serialize telemetry payload BEFORE any lease mutation.
        payload = self._logger.prepare_attempt(event)

        # Verify lease ownership BEFORE appending telemetry so mismatched attempts fail cleanly.
        if event.lease_id is not None:
            self._store.verify_lease_ownership(
                event.lease_id,
                campaign_id=event.campaign_id,
                task_id=event.task_id,
                attempt_id=event.attempt_id,
                provider=event.provider,
            )

        log_path = self._logger.append_attempt_bytes(payload)

        lease_state: LeaseState | None = None
        if event.lease_id is not None:
            lease_state = self._store.mark_lease_pending_poll_release(
                event.lease_id,
                campaign_id=event.campaign_id,
                task_id=event.task_id,
                attempt_id=event.attempt_id,
                provider=event.provider,
                completed_at_utc=event.recorded_at_utc,
            )

        return RecordResult(
            event="attempt",
            event_id=event.event_id,
            recorded_at_utc=event.recorded_at_utc,
            log_path=log_path,
            lease_state=lease_state,
        )

    def record_task(self, event: TaskEvent) -> RecordResult:
        _validate_non_empty(event.event_id, "event_id")
        _validate_non_empty(event.campaign_id, "campaign_id")
        _validate_non_empty(event.task_id, "task_id")

        log_path = self._logger.append_task(event)
        return RecordResult(
            event="task",
            event_id=event.event_id,
            recorded_at_utc=event.recorded_at_utc,
            log_path=log_path,
            lease_state=None,
        )
