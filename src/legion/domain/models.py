"""Pure immutable domain models, enums, and exact basis-point helpers."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Protocol

from legion.domain.errors import InvalidInputError

SCHEMA_VERSION = 1
BPS_SCALE = 10_000


class Provider(StrEnum):
    GOOGLE = "google"
    OPENAI = "openai"
    PRIME = "prime"
    OPENROUTER = "openrouter"
    GROQ = "groq"
    OPENCODE = "opencode"
    LOCAL = "local"


PI_PROVIDERS = frozenset({Provider.OPENROUTER, Provider.GROQ, Provider.OPENCODE})


class QuotaProvider(StrEnum):
    GOOGLE = "google"
    OPENAI = "openai"


class TaskKind(StrEnum):
    IMPLEMENTATION = "IMPLEMENTATION"
    ADVERSARIAL_REVIEW = "ADVERSARIAL_REVIEW"
    CODE_REVIEW = "CODE_REVIEW"
    TEST_DESIGN = "TEST_DESIGN"
    ARCHITECTURE = "ARCHITECTURE"


class Outcome(StrEnum):
    ACCEPTED = "ACCEPTED"
    STALL_RETRY = "STALL_RETRY"
    TEST_FAILURE = "TEST_FAILURE"
    REVIEW_REJECTION = "REVIEW_REJECTION"
    ERROR = "ERROR"
    CANCELLED = "CANCELLED"


class TaskStatus(StrEnum):
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    BLOCKED = "BLOCKED"
    CANCELLED = "CANCELLED"


class Sensitivity(StrEnum):
    NONSENSITIVE = "nonsensitive"
    IN_HOUSE = "in_house"
    LOCAL_ONLY = "local_only"


class Privacy(StrEnum):
    PUBLIC = "public"
    PRIVATE = "private"
    RESTRICTED = "restricted"
    LOCAL_ONLY = "local-only"


class AssuranceTier(StrEnum):
    LIGHTWEIGHT = "lightweight"
    STANDARD = "standard"
    HIGH_ASSURANCE = "high-assurance"


class QuotaStatus(StrEnum):
    FRESH = "fresh"
    CACHED = "cached"
    DEGRADED = "degraded"
    UNAVAILABLE = "unavailable"


class LeaseState(StrEnum):
    ACTIVE = "active"
    PENDING_POLL_RELEASE = "pending_poll_release"
    RELEASED = "released"
    EXPIRED = "expired"
    CANCELLED = "cancelled"


class DispatchState(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    TIMED_OUT = "timed_out"
    CANCELLED = "cancelled"


class MeasurementStatus(StrEnum):
    MEASURED = "measured"
    UNAVAILABLE = "unavailable"


class Clock(Protocol):
    def now_utc(self) -> datetime: ...
    def monotonic(self) -> float: ...


class SystemClock:
    def now_utc(self) -> datetime:
        return datetime.now(UTC)

    def monotonic(self) -> float:
        return time.monotonic()


def format_utc(dt: datetime) -> str:
    if dt.tzinfo is None:
        raise InvalidInputError("Datetime must be timezone-aware")
    return dt.astimezone(UTC).isoformat().replace("+00:00", "Z")


def parse_utc(raw: str) -> datetime:
    text = raw.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError as exc:
        raise InvalidInputError(f"Invalid RFC3339 timestamp: {raw!r}") from exc
    if parsed.tzinfo is None:
        raise InvalidInputError(f"Timestamp must include timezone: {raw!r}")
    return parsed.astimezone(UTC)


def fraction_to_bps(value: float, *, field_name: str = "fraction") -> int:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise InvalidInputError(f"{field_name} must be a finite number")
    if isinstance(value, float) and not math.isfinite(value):
        raise InvalidInputError(f"{field_name} must be a finite number")
    if value < 0 or value > 1:
        raise InvalidInputError(f"{field_name} must be in [0.0, 1.0], got {value}")
    return round(float(value) * BPS_SCALE)


def percent_to_bps(value: float, *, field_name: str = "percent") -> int:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise InvalidInputError(f"{field_name} must be a finite number")
    if isinstance(value, float) and not math.isfinite(value):
        raise InvalidInputError(f"{field_name} must be a finite number")
    if value < 0 or value > 100:
        raise InvalidInputError(f"{field_name} must be in [0.0, 100.0], got {value}")
    return round(float(value) * 100)


def bps_to_pct(bps: int | None) -> float | None:
    if bps is None:
        return None
    return round(bps / BPS_SCALE, 4)


@dataclass(frozen=True)
class ProviderQuotaSnapshot:
    provider: QuotaProvider
    status: QuotaStatus
    poll_started_at_utc: datetime | None
    polled_at_utc: datetime | None
    used_5h_bps: int | None
    reset_5h_at_utc: datetime | None
    used_wk_bps: int | None
    reset_wk_at_utc: datetime | None
    consecutive_failures: int = 0
    stale: bool = False
    source_age_sec: float | None = None
    error: str | None = None
    plan_type: str | None = None

    @property
    def remaining_wk_bps(self) -> int | None:
        if self.used_wk_bps is None:
            return None
        return max(0, BPS_SCALE - self.used_wk_bps)

    def to_dict(self) -> dict[str, Any]:
        return {
            "provider": self.provider.value,
            "status": self.status.value,
            "poll_started_at_utc": (
                format_utc(self.poll_started_at_utc) if self.poll_started_at_utc is not None else None
            ),
            "polled_at_utc": format_utc(self.polled_at_utc) if self.polled_at_utc is not None else None,
            "used_5h_bps": self.used_5h_bps,
            "used_5h_pct": bps_to_pct(self.used_5h_bps),
            "reset_5h_at": format_utc(self.reset_5h_at_utc) if self.reset_5h_at_utc is not None else None,
            "used_wk_bps": self.used_wk_bps,
            "used_wk_pct": bps_to_pct(self.used_wk_bps),
            "remaining_wk_bps": self.remaining_wk_bps,
            "remaining_wk_pct": bps_to_pct(self.remaining_wk_bps),
            "reset_wk_at": format_utc(self.reset_wk_at_utc) if self.reset_wk_at_utc is not None else None,
            "consecutive_failures": self.consecutive_failures,
            "stale": self.stale,
            "source_age_sec": round(self.source_age_sec, 3) if self.source_age_sec is not None else None,
            "error": self.error,
            "plan_type": self.plan_type,
        }


@dataclass(frozen=True)
class QuotaSnapshotEvent:
    event_id: str
    recorded_at_utc: datetime
    snapshot: ProviderQuotaSnapshot

    def to_record(self) -> dict[str, Any]:
        snap = self.snapshot
        return {
            "schema_version": SCHEMA_VERSION,
            "event": "quota_snapshot",
            "event_id": self.event_id,
            "recorded_at_utc": format_utc(self.recorded_at_utc),
            "provider": snap.provider.value,
            "status": snap.status.value,
            "poll_started_at_utc": (
                format_utc(snap.poll_started_at_utc) if snap.poll_started_at_utc is not None else None
            ),
            "polled_at_utc": format_utc(snap.polled_at_utc) if snap.polled_at_utc is not None else None,
            "used_5h_bps": snap.used_5h_bps,
            "used_5h_pct": bps_to_pct(snap.used_5h_bps),
            "reset_5h_at": format_utc(snap.reset_5h_at_utc) if snap.reset_5h_at_utc is not None else None,
            "used_wk_bps": snap.used_wk_bps,
            "used_wk_pct": bps_to_pct(snap.used_wk_bps),
            "remaining_wk_bps": snap.remaining_wk_bps,
            "remaining_wk_pct": bps_to_pct(snap.remaining_wk_bps),
            "reset_wk_at": format_utc(snap.reset_wk_at_utc) if snap.reset_wk_at_utc is not None else None,
            "consecutive_failures": snap.consecutive_failures,
            "stale": snap.stale,
            "source_age_sec": round(snap.source_age_sec, 3) if snap.source_age_sec is not None else None,
            "error": snap.error,
            "plan_type": snap.plan_type,
        }


@dataclass(frozen=True)
class AttemptEvent:
    event_id: str
    recorded_at_utc: datetime
    campaign_id: str
    task_id: str
    attempt_id: str
    provider: Provider
    model: str
    kind: TaskKind
    outcome: Outcome
    lease_id: str | None = None
    slice_name: str | None = None
    role: str | None = None
    effort: str | None = None
    measurement_status: MeasurementStatus = MeasurementStatus.UNAVAILABLE
    input_tokens: int | None = None
    cached_input_tokens: int | None = None
    output_tokens: int | None = None
    reasoning_tokens: int | None = None
    total_tokens: int | None = None
    duration_sec: float | None = None
    cost_usd: float | None = None
    notes: str | None = None

    def to_record(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "event": "attempt",
            "event_id": self.event_id,
            "recorded_at_utc": format_utc(self.recorded_at_utc),
            "campaign_id": self.campaign_id,
            "task_id": self.task_id,
            "attempt_id": self.attempt_id,
            "lease_id": self.lease_id,
            "slice": self.slice_name,
            "role": self.role,
            "provider": self.provider.value,
            "model": self.model,
            "kind": self.kind.value,
            "effort": self.effort,
            "outcome": self.outcome.value,
            "measurement_status": self.measurement_status.value,
            "input_tokens": self.input_tokens,
            "cached_input_tokens": self.cached_input_tokens,
            "output_tokens": self.output_tokens,
            "reasoning_tokens": self.reasoning_tokens,
            "total_tokens": self.total_tokens,
            "duration_sec": self.duration_sec,
            "cost_usd": self.cost_usd,
            "notes": self.notes,
        }


@dataclass(frozen=True)
class ModelResolution:
    role: str
    provider: Provider
    model: str
    harness_alias: str
    effort: str
    catalog_revision: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "role": self.role,
            "provider": self.provider.value,
            "model": self.model,
            "harness_alias": self.harness_alias,
            "effort": self.effort,
            "catalog_revision": self.catalog_revision,
        }


@dataclass(frozen=True)
class LeaseRecord:
    lease_id: str
    campaign_id: str
    task_id: str
    attempt_id: str
    provider: QuotaProvider
    est_5h_bps: int
    est_wk_bps: int
    state: LeaseState
    created_at_utc: datetime
    expires_at_utc: datetime
    completed_at_utc: datetime | None = None
    released_at_utc: datetime | None = None
    cancel_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "lease_id": self.lease_id,
            "campaign_id": self.campaign_id,
            "task_id": self.task_id,
            "attempt_id": self.attempt_id,
            "provider": self.provider.value,
            "est_5h_bps": self.est_5h_bps,
            "est_wk_bps": self.est_wk_bps,
            "state": self.state.value,
            "created_at_utc": format_utc(self.created_at_utc),
            "expires_at_utc": format_utc(self.expires_at_utc),
            "completed_at_utc": (
                format_utc(self.completed_at_utc) if self.completed_at_utc is not None else None
            ),
            "released_at_utc": (
                format_utc(self.released_at_utc) if self.released_at_utc is not None else None
            ),
            "cancel_reason": self.cancel_reason,
        }


@dataclass(frozen=True)
class DispatchRecord:
    dispatch_id: str
    lease_id: str | None
    campaign_id: str
    task_id: str
    attempt_id: str
    kind: TaskKind
    provider: Provider
    model: str
    harness_alias: str
    role: str
    effort: str
    state: DispatchState
    created_at_utc: datetime
    privacy: Privacy | None = None
    repo: str | None = None
    author_provider: Provider | None = None
    started_at_utc: datetime | None = None
    finished_at_utc: datetime | None = None
    exit_code: int | None = None
    duration_sec: float | None = None
    cmd_basename: str | None = None
    input_tokens: int | None = None
    cached_input_tokens: int | None = None
    output_tokens: int | None = None
    reasoning_tokens: int | None = None
    total_tokens: int | None = None
    cost_usd: float | None = None
    pi_binding: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "dispatch_id": self.dispatch_id,
            "lease_id": self.lease_id,
            "campaign_id": self.campaign_id,
            "task_id": self.task_id,
            "attempt_id": self.attempt_id,
            "kind": self.kind.value,
            "provider": self.provider.value,
            "model": self.model,
            "harness_alias": self.harness_alias,
            "role": self.role,
            "effort": self.effort,
            "state": self.state.value,
            "created_at_utc": format_utc(self.created_at_utc),
            "started_at_utc": format_utc(self.started_at_utc) if self.started_at_utc is not None else None,
            "finished_at_utc": (
                format_utc(self.finished_at_utc) if self.finished_at_utc is not None else None
            ),
            "exit_code": self.exit_code,
            "duration_sec": round(self.duration_sec, 3) if self.duration_sec is not None else None,
            "cmd_basename": self.cmd_basename,
            "author_provider": self.author_provider,
            "privacy": self.privacy,
            "input_tokens": self.input_tokens,
            "cached_input_tokens": self.cached_input_tokens,
            "output_tokens": self.output_tokens,
            "reasoning_tokens": self.reasoning_tokens,
            "total_tokens": self.total_tokens,
            "cost_usd": self.cost_usd,
        }


@dataclass(frozen=True)
class RouteRequest:
    campaign_id: str
    task_id: str
    attempt_id: str
    kind: TaskKind
    sensitivity: Sensitivity
    assurance_tier: AssuranceTier = AssuranceTier.STANDARD
    author_provider: Provider | None = None
    est_tokens: int | None = None
    est_5h_bps: int | None = None
    est_wk_bps: int | None = None
    allow_prime: bool = True
    lease_ttl_sec: int = 1800
    refresh: bool = False
    dry_run: bool = False
    pi_model: str | None = None
    privacy: Privacy | None = None
    parent_dispatch_id: str | None = None
    repo: str | None = None
    author_model: str | None = None
    pi_reads: tuple[str, ...] = ()
    pi_excerpts: tuple[str, ...] = ()
    pi_task_digest: str | None = None
    pi_roles: tuple[str, ...] = ()
    pi_retry_of: str | None = None
    pi_pivot: dict[str, Any] | None = None
    pi_binding: str | None = None


@dataclass(frozen=True)
class CandidateEvaluation:
    provider: QuotaProvider
    eligible: bool
    excluded_reasons: tuple[str, ...]
    score: float | None
    pace_ratio: float | None
    used_wk_bps: int | None
    used_5h_bps: int | None
    inflight_wk_bps: int
    inflight_5h_bps: int
    active_leases: int
    projected_rem_wk_bps: int | None
    projected_used_5h_bps: int | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "eligible": self.eligible,
            "excluded_reasons": list(self.excluded_reasons),
            "score": round(self.score, 4) if self.score is not None else None,
            "pace_ratio": round(self.pace_ratio, 4) if self.pace_ratio is not None else None,
            "used_wk_bps": self.used_wk_bps,
            "used_5h_bps": self.used_5h_bps,
            "inflight_wk_bps": self.inflight_wk_bps,
            "inflight_5h_bps": self.inflight_5h_bps,
            "active_leases": self.active_leases,
            "projected_rem_wk_bps": self.projected_rem_wk_bps,
            "projected_used_5h_bps": self.projected_used_5h_bps,
        }


@dataclass(frozen=True)
class RouteDecision:
    decision: str
    campaign_id: str
    task_id: str
    attempt_id: str
    lease_id: str | None
    lease_replayed: bool
    selected: ModelResolution | None
    selected_score: float | None
    selected_pace_ratio: float | None
    candidates: dict[QuotaProvider, CandidateEvaluation]
    warnings: tuple[str, ...] = ()
    dispatch_id: str | None = None

    @property
    def all_quota_unavailable(self) -> bool:
        return (
            self.selected is None
            and bool(self.candidates)
            and all("QUOTA_UNAVAILABLE" in c.excluded_reasons for c in self.candidates.values())
        )

    def to_dict(self) -> dict[str, Any]:
        sel_dict: dict[str, Any] | None = None
        if self.selected is not None:
            sel_dict = {
                **self.selected.to_dict(),
                "score": round(self.selected_score, 4) if self.selected_score is not None else None,
                "pace_ratio": (
                    round(self.selected_pace_ratio, 4) if self.selected_pace_ratio is not None else None
                ),
            }
        return {
            "schema_version": SCHEMA_VERSION,
            "decision": self.decision,
            "campaign_id": self.campaign_id,
            "task_id": self.task_id,
            "attempt_id": self.attempt_id,
            "dispatch_id": self.dispatch_id,
            "lease_id": self.lease_id,
            "lease_replayed": self.lease_replayed,
            "selected": sel_dict,
            "candidates": {p.value: c.to_dict() for p, c in self.candidates.items()},
            "warnings": list(self.warnings),
        }


@dataclass(frozen=True)
class TaskEvent:
    event_id: str
    recorded_at_utc: datetime
    campaign_id: str
    task_id: str
    kind: TaskKind
    status: TaskStatus
    final_provider: Provider | None = None
    final_model: str | None = None
    slice_name: str | None = None
    notes: str | None = None

    def to_record(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "event": "task",
            "event_id": self.event_id,
            "recorded_at_utc": format_utc(self.recorded_at_utc),
            "campaign_id": self.campaign_id,
            "task_id": self.task_id,
            "slice": self.slice_name,
            "kind": self.kind.value,
            "status": self.status.value,
            "final_provider": self.final_provider.value if self.final_provider is not None else None,
            "final_model": self.final_model,
            "notes": self.notes,
        }
