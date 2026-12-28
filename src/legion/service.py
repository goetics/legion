"""Synchronous, transport-neutral LegionService facade (shared seam for CLI and future M4 MCP)."""

from __future__ import annotations

import math
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any, Literal, Protocol

from legion.config import LegionConfig
from legion.domain.errors import ExecPolicyError, InvalidInputError, NoEligibleProviderError, QuotaPollError
from legion.domain.models import (
    BPS_SCALE,
    PI_PROVIDERS,
    SCHEMA_VERSION,
    AssuranceTier,
    AttemptEvent,
    Clock,
    DispatchRecord,
    DispatchState,
    LeaseRecord,
    LeaseState,
    MeasurementStatus,
    ModelResolution,
    Outcome,
    Privacy,
    Provider,
    ProviderQuotaSnapshot,
    QuotaProvider,
    QuotaSnapshotEvent,
    QuotaStatus,
    RouteDecision,
    RouteRequest,
    Sensitivity,
    SystemClock,
    TaskEvent,
    TaskKind,
    format_utc,
)
from legion.exec.runner import capture_signals, run_subprocess
from legion.quota.agy import AgyPoller
from legion.quota.codex import CodexPoller
from legion.routing.constraints import requires_cross_provider
from legion.state.store import MAX_LEASE_TTL_SEC, CoordStore
from legion.telemetry.logger import TelemetryLogger
from legion.telemetry.reporter import ReportResult, generate_report, parse_since_window
from legion.worker import pi_policy
from legion.worker.adapters import WorkerMode, WorkerProvider
from legion.worker.runner import WorkerRunResult, finalize_worker, run_worker

_MAX_ERROR_DIAGNOSTIC_BYTES = 512

_WORKER_PROVIDER_MAP: dict[WorkerProvider, tuple[Provider, str]] = {
    "prime": (Provider.PRIME, "prime-agent"),
    "codex": (Provider.OPENAI, "codex"),
    "agy": (Provider.GOOGLE, "agy"),
}


def _default_worker_model(provider: WorkerProvider, routed_model: str) -> str | None:
    if provider == "pi":
        return routed_model
    if provider == "codex":
        return routed_model.removeprefix("openai/")
    if provider == "agy":
        return routed_model.removeprefix("google/")
    return None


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


@dataclass(frozen=True)
class ExecResult:
    dispatch: DispatchRecord
    lease_state: LeaseState | None
    child_exit_code: int | None
    timed_out: bool
    interrupted_signal: int | None
    duration_sec: float
    recorded_event_id: str | None
    recorded_outcome: Outcome | None
    spawn_error: str | None = None

    @property
    def succeeded(self) -> bool:
        return (
            not self.timed_out
            and self.interrupted_signal is None
            and self.spawn_error is None
            and self.child_exit_code == 0
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "succeeded": self.succeeded,
            "dispatch": self.dispatch.to_dict(),
            "lease_state": self.lease_state.value if self.lease_state is not None else "none",
            "child_exit_code": self.child_exit_code,
            "timed_out": self.timed_out,
            "interrupted_signal": self.interrupted_signal,
            "duration_sec": round(self.duration_sec, 3),
            "recorded_event_id": self.recorded_event_id,
            "recorded_outcome": (self.recorded_outcome.value if self.recorded_outcome is not None else None),
            "spawn_error": self.spawn_error,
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
        self._coord_store: CoordStore | None = None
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

    @property
    def _store(self) -> CoordStore:
        if self._coord_store is None:
            self._coord_store = CoordStore(self._state_dir / "state" / "coord.sqlite3")
        return self._coord_store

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

    def route(self, request: RouteRequest) -> RouteDecision:
        _validate_non_empty(request.campaign_id, "campaign_id")
        _validate_non_empty(request.task_id, "task_id")
        _validate_non_empty(request.attempt_id, "attempt_id")
        try:
            norm_sensitivity = Sensitivity(request.sensitivity)
            norm_kind = TaskKind(request.kind)
            norm_tier = AssuranceTier(request.assurance_tier)
        except ValueError as exc:
            raise InvalidInputError(f"Invalid routing enum value: {exc}") from exc

        if request.lease_ttl_sec <= 0 or request.lease_ttl_sec > MAX_LEASE_TTL_SEC:
            raise InvalidInputError(
                f"lease_ttl_sec must be in [1, {MAX_LEASE_TTL_SEC}], got {request.lease_ttl_sec}"
            )
        if request.est_tokens is not None and request.est_tokens <= 0:
            raise InvalidInputError(f"est_tokens must be > 0, got {request.est_tokens}")
        if request.est_5h_bps is not None and not (0 <= request.est_5h_bps <= BPS_SCALE):
            raise InvalidInputError(f"est_5h_bps must be in [0, {BPS_SCALE}], got {request.est_5h_bps}")
        if request.est_wk_bps is not None and not (0 <= request.est_wk_bps <= BPS_SCALE):
            raise InvalidInputError(f"est_wk_bps must be in [0, {BPS_SCALE}], got {request.est_wk_bps}")

        if requires_cross_provider(norm_kind, norm_tier) and request.author_provider is None:
            raise InvalidInputError(
                f"author_provider is required for kind={norm_kind.value} at assurance_tier={norm_tier.value}"
            )

        warnings: list[str] = []

        # Legacy callers explicitly classify via sensitivity. Pi requires a separate public grant.
        privacy = request.privacy or (
            Privacy.PUBLIC
            if request.pi_model is None and norm_sensitivity is Sensitivity.NONSENSITIVE
            else Privacy.PRIVATE
        )
        if norm_sensitivity is Sensitivity.LOCAL_ONLY:
            privacy = Privacy.LOCAL_ONLY
        elif norm_sensitivity is Sensitivity.IN_HOUSE and privacy is Privacy.PUBLIC:
            privacy = Privacy.PRIVATE
        repo = Path(request.repo) if request.repo else None
        privacy = self._config.effective_privacy(privacy, repo)
        previous = self._store.prior_privacy(request)
        if previous:
            privacy = max(privacy, previous, key=list(Privacy).index)
        if request.parent_dispatch_id:
            parent = self._store.get_dispatch(dispatch_id=request.parent_dispatch_id)
            if parent.campaign_id != request.campaign_id or parent.privacy is None:
                raise InvalidInputError("Unverified parent dispatch")
            privacy = max(privacy, parent.privacy, key=list(Privacy).index)
        explicit_privacy = request.privacy is not None
        request = replace(
            request, privacy=privacy, kind=norm_kind, sensitivity=norm_sensitivity, assurance_tier=norm_tier
        )
        if not request.pi_model and (
            request.pi_reads
            or request.pi_task_digest
            or request.pi_excerpts
            or request.pi_roles
            or request.pi_retry_of
            or request.pi_pivot
            or request.author_model
        ):
            raise InvalidInputError("Pi options require --pi-model")
        if request.pi_model is not None:
            if (
                privacy in {Privacy.RESTRICTED, Privacy.LOCAL_ONLY}
                or norm_sensitivity is not Sensitivity.NONSENSITIVE
            ):
                raise NoEligibleProviderError("privacy_ineligible: Pi requires nonsensitive scope")
            if norm_kind not in {TaskKind.IMPLEMENTATION, TaskKind.CODE_REVIEW}:
                if norm_kind is TaskKind.ADVERSARIAL_REVIEW:
                    raise NoEligibleProviderError(
                        "adversarial review requires qualified role and approved Ars policy"
                    )
                raise NoEligibleProviderError("unsupported Pi task kind")
            if norm_kind is TaskKind.CODE_REVIEW and request.author_provider is None:
                raise NoEligibleProviderError("Pi review requires an independent author provider")
            model = pi_policy.select(request, self._config, self._state_dir)
            request = replace(request, pi_binding=pi_policy.binding(request, model, self._config))
            resolution = ModelResolution(
                role=model.role,
                provider=model.provider,
                model=model.id,
                effort=model.effort,
                harness_alias="pi-runner",
                catalog_revision="roles.toml@2026-12-28",
            )
            dispatch_id, replayed = self._store.admit_non_metered_dispatch(
                request=request,
                resolution=resolution,
                clock=self._clock,
            )
            return RouteDecision(
                decision="SELECTED",
                campaign_id=request.campaign_id,
                task_id=request.task_id,
                attempt_id=request.attempt_id,
                lease_id=None,
                lease_replayed=replayed,
                selected=resolution,
                selected_score=None,
                selected_pace_ratio=None,
                candidates={},
                warnings=(),
                dispatch_id=dispatch_id,
            )
        if privacy is Privacy.PRIVATE and (
            norm_sensitivity is Sensitivity.NONSENSITIVE
            or request.parent_dispatch_id
            or explicit_privacy
            or self._config.privacy_default
            or self._config.privacy_paths
        ):
            raise NoEligibleProviderError("privacy_ineligible: external workers lack verified approval")
        if privacy is Privacy.LOCAL_ONLY:
            norm_sensitivity = Sensitivity.LOCAL_ONLY
        elif privacy is Privacy.RESTRICTED:
            raise NoEligibleProviderError("privacy_ineligible: no approved restricted infrastructure")

        # Non-metered fast paths: never poll cloud providers on local_only or eligible PRIME-first.
        if norm_sensitivity is Sensitivity.LOCAL_ONLY:
            if requires_cross_provider(norm_kind, norm_tier) and request.author_provider is Provider.LOCAL:
                return RouteDecision(
                    decision="NO_ELIGIBLE_PROVIDER",
                    campaign_id=request.campaign_id,
                    task_id=request.task_id,
                    attempt_id=request.attempt_id,
                    lease_id=None,
                    lease_replayed=False,
                    selected=None,
                    selected_score=None,
                    selected_pace_ratio=None,
                    candidates={},
                    warnings=(
                        "LOCAL_ONLY_SELF_REVIEW_BLOCKED: cannot select local provider to review local author",
                    ),
                )
            resolution = self._config.resolve_model(Provider.LOCAL, norm_kind, norm_tier)
            dispatch_id, replayed = self._store.admit_non_metered_dispatch(
                request=replace(request, sensitivity=norm_sensitivity),
                resolution=resolution,
                clock=self._clock,
            )
            return RouteDecision(
                decision="SELECTED",
                campaign_id=request.campaign_id,
                task_id=request.task_id,
                attempt_id=request.attempt_id,
                lease_id=None,
                lease_replayed=replayed,
                selected=resolution,
                selected_score=None,
                selected_pace_ratio=None,
                candidates={},
                warnings=("LOCAL_ONLY_EGRESS: routed to local_bounded without cloud poll",),
                dispatch_id=dispatch_id,
            )

        if (
            norm_sensitivity is Sensitivity.NONSENSITIVE
            and norm_kind is TaskKind.IMPLEMENTATION
            and request.allow_prime
        ):
            resolution = self._config.resolve_model(Provider.PRIME, norm_kind, norm_tier)
            dispatch_id, replayed = self._store.admit_non_metered_dispatch(
                request=replace(request, sensitivity=norm_sensitivity),
                resolution=resolution,
                clock=self._clock,
            )
            return RouteDecision(
                decision="SELECTED",
                campaign_id=request.campaign_id,
                task_id=request.task_id,
                attempt_id=request.attempt_id,
                lease_id=None,
                lease_replayed=replayed,
                selected=resolution,
                selected_score=None,
                selected_pace_ratio=None,
                candidates={},
                warnings=("PRIME_FIRST: routed nonsensitive implementation to PRIME without cloud lease",),
                dispatch_id=dispatch_id,
            )

        est_tokens = request.est_tokens
        if est_tokens is None:
            est_tokens = self._config.default_est_tokens(norm_kind)
            warnings.append(f"est_tokens omitted; using conservative default {est_tokens}")

        req_5h_bps = (
            request.est_5h_bps
            if request.est_5h_bps is not None
            else self._config.default_est_5h_bps(norm_kind)
        )
        req_wk_bps = (
            request.est_wk_bps
            if request.est_wk_bps is not None
            else self._config.default_est_wk_bps(norm_kind)
        )

        # Poll cloud providers OUTSIDE the SQLite admission transaction.
        quota_res = self.get_quota(
            providers=(QuotaProvider.GOOGLE, QuotaProvider.OPENAI),
            sensitivity=norm_sensitivity,
            refresh=request.refresh,
        )
        warnings.extend(quota_res.warnings)

        norm_req = replace(
            request,
            kind=norm_kind,
            sensitivity=norm_sensitivity,
            assurance_tier=norm_tier,
            est_tokens=est_tokens,
            est_5h_bps=req_5h_bps,
            est_wk_bps=req_wk_bps,
        )

        winner, lease, dispatch_id, replayed, evaluations = self._store.admit_route_atomically(
            request=norm_req,
            est_tokens=est_tokens,
            req_5h_bps=req_5h_bps,
            req_wk_bps=req_wk_bps,
            clock=self._clock,
            config=self._config,
        )

        if winner is None:
            return RouteDecision(
                decision="NO_ELIGIBLE_PROVIDER",
                campaign_id=request.campaign_id,
                task_id=request.task_id,
                attempt_id=request.attempt_id,
                lease_id=None,
                lease_replayed=False,
                selected=None,
                selected_score=None,
                selected_pace_ratio=None,
                candidates=evaluations,
                warnings=tuple(warnings),
            )

        selected_model = self._config.resolve_model(Provider(winner.value), norm_kind, norm_tier)
        winner_eval = evaluations.get(winner)
        return RouteDecision(
            decision="SELECTED",
            campaign_id=request.campaign_id,
            task_id=request.task_id,
            attempt_id=request.attempt_id,
            lease_id=lease.lease_id if lease is not None else None,
            lease_replayed=replayed,
            selected=selected_model,
            selected_score=winner_eval.score if winner_eval is not None else None,
            selected_pace_ratio=winner_eval.pace_ratio if winner_eval is not None else None,
            candidates=evaluations,
            warnings=tuple(warnings),
            dispatch_id=dispatch_id,
        )

    def get_dispatch(
        self,
        *,
        dispatch_id: str | None = None,
        lease_id: str | None = None,
    ) -> DispatchRecord:
        if dispatch_id is not None:
            _validate_non_empty(dispatch_id, "dispatch_id")
        if lease_id is not None:
            _validate_non_empty(lease_id, "lease_id")
        return self._store.get_dispatch(dispatch_id=dispatch_id, lease_id=lease_id)

    def exec_dispatch(
        self,
        *,
        cmd: Sequence[str],
        dispatch_id: str | None = None,
        lease_id: str | None = None,
        cwd: Path | None = None,
        timeout_sec: float | None = None,
        on_zero: Literal["defer", "accept"] = "defer",
        log_file: Path | None = None,
        stdout_to_stderr: bool = False,
        heartbeat_interval_override_sec: float | None = None,
    ) -> ExecResult:
        if not cmd or not cmd[0].strip():
            raise InvalidInputError("Command must be non-empty")
        if timeout_sec is not None and (not math.isfinite(timeout_sec) or timeout_sec <= 0.0):
            raise InvalidInputError(f"timeout_sec must be a finite number > 0, got {timeout_sec}")
        if on_zero not in {"defer", "accept"}:
            raise InvalidInputError(f"on_zero must be 'defer' or 'accept', got {on_zero!r}")
        if dispatch_id is not None:
            _validate_non_empty(dispatch_id, "dispatch_id")
        if lease_id is not None:
            _validate_non_empty(lease_id, "lease_id")
        if cwd is not None and not cwd.is_dir():
            raise InvalidInputError(f"cwd does not exist or is not a directory: {cwd}")

        target_disp = self._store.get_dispatch(dispatch_id=dispatch_id, lease_id=lease_id)
        if (
            target_disp.privacy
            and self._config.effective_privacy(target_disp.privacy, cwd or Path.cwd())
            is not target_disp.privacy
        ):
            raise InvalidInputError("privacy_ineligible: execution policy changed")
        if target_disp.repo and Path(target_disp.repo).resolve() != (cwd or Path.cwd()).resolve():
            raise InvalidInputError("Dispatch repository mismatch")
        if target_disp.provider in PI_PROVIDERS:
            raise InvalidInputError("Pi dispatches require worker run")
        allowed_bins = self._config.allowed_binaries_for(target_disp.provider)
        cmd_basename = Path(cmd[0]).name

        claimed_disp, lease_rec = self._store.claim_dispatch_for_exec(
            dispatch_id=target_disp.dispatch_id,
            lease_id=lease_id,
            cmd_basename=cmd_basename,
            allowed_binaries=allowed_bins,
            now_utc=self._clock.now_utc(),
        )

        hb_interval: float | None = None
        hb_callback = None
        if lease_rec is not None:
            ttl_sec = max(1.0, (lease_rec.expires_at_utc - lease_rec.created_at_utc).total_seconds())
            hb_interval = (
                heartbeat_interval_override_sec
                if heartbeat_interval_override_sec is not None
                else max(1.0, ttl_sec * self._config.exec_heartbeat_fraction)
            )
            extend_sec = min(MAX_LEASE_TTL_SEC, max(60, round(ttl_sec)))
            active_lease_id = lease_rec.lease_id

            def _renew() -> None:
                self._store.renew_lease(active_lease_id, extend_sec=extend_sec, clock=self._clock)

            hb_callback = _renew

        run_res = run_subprocess(
            cmd,
            cwd=cwd,
            timeout_sec=timeout_sec,
            kill_grace_sec=self._config.exec_kill_grace_sec,
            log_file=log_file,
            stdout_to_stderr=stdout_to_stderr,
            heartbeat_interval_sec=hb_interval,
            on_heartbeat=hb_callback,
            clock=self._clock,
        )

        finished_now = self._clock.now_utc()
        lease_state: LeaseState | None = None
        recorded_event_id: str | None = None
        recorded_outcome: Outcome | None = None

        if run_res.interrupted_signal is not None:
            final_disp_state = DispatchState.CANCELLED
            if claimed_disp.lease_id is not None:
                cancelled = self._store.cancel_lease(
                    claimed_disp.lease_id,
                    reason=f"exec interrupted by signal {run_res.interrupted_signal}",
                    clock=self._clock,
                )
                lease_state = cancelled.state
            rec = self.record_attempt(
                AttemptEvent(
                    event_id=str(uuid.uuid4()),
                    recorded_at_utc=finished_now,
                    campaign_id=claimed_disp.campaign_id,
                    task_id=claimed_disp.task_id,
                    attempt_id=claimed_disp.attempt_id,
                    provider=claimed_disp.provider,
                    model=claimed_disp.model,
                    kind=claimed_disp.kind,
                    outcome=Outcome.CANCELLED,
                    lease_id=claimed_disp.lease_id,
                    role=claimed_disp.role,
                    effort=claimed_disp.effort,
                    measurement_status=MeasurementStatus.MEASURED,
                    duration_sec=round(run_res.duration_sec, 3),
                    notes=f"exec interrupted by signal {run_res.interrupted_signal}",
                )
            )
            recorded_event_id = rec.event_id
            recorded_outcome = Outcome.CANCELLED
            if rec.lease_state is not None:
                lease_state = rec.lease_state
        elif run_res.spawn_error is not None:
            final_disp_state = DispatchState.FAILED
            if claimed_disp.lease_id is not None:
                cancelled = self._store.cancel_lease(
                    claimed_disp.lease_id,
                    reason=f"exec spawn failed: {_sanitize_error_diagnostic(run_res.spawn_error, 128)}",
                    clock=self._clock,
                )
                lease_state = cancelled.state
            rec = self.record_attempt(
                AttemptEvent(
                    event_id=str(uuid.uuid4()),
                    recorded_at_utc=finished_now,
                    campaign_id=claimed_disp.campaign_id,
                    task_id=claimed_disp.task_id,
                    attempt_id=claimed_disp.attempt_id,
                    provider=claimed_disp.provider,
                    model=claimed_disp.model,
                    kind=claimed_disp.kind,
                    outcome=Outcome.ERROR,
                    lease_id=claimed_disp.lease_id,
                    role=claimed_disp.role,
                    effort=claimed_disp.effort,
                    measurement_status=MeasurementStatus.MEASURED,
                    duration_sec=round(run_res.duration_sec, 3),
                    notes=f"exec spawn failed: {_sanitize_error_diagnostic(run_res.spawn_error, 256)}",
                )
            )
            recorded_event_id = rec.event_id
            recorded_outcome = Outcome.ERROR
            if rec.lease_state is not None:
                lease_state = rec.lease_state
        elif run_res.timed_out:
            final_disp_state = DispatchState.TIMED_OUT
            rec = self.record_attempt(
                AttemptEvent(
                    event_id=str(uuid.uuid4()),
                    recorded_at_utc=finished_now,
                    campaign_id=claimed_disp.campaign_id,
                    task_id=claimed_disp.task_id,
                    attempt_id=claimed_disp.attempt_id,
                    provider=claimed_disp.provider,
                    model=claimed_disp.model,
                    kind=claimed_disp.kind,
                    outcome=Outcome.STALL_RETRY,
                    lease_id=claimed_disp.lease_id,
                    role=claimed_disp.role,
                    effort=claimed_disp.effort,
                    measurement_status=MeasurementStatus.MEASURED,
                    duration_sec=round(run_res.duration_sec, 3),
                    notes=f"exec timed out after {timeout_sec:.1f}s" if timeout_sec else "exec timed out",
                )
            )
            recorded_event_id = rec.event_id
            recorded_outcome = Outcome.STALL_RETRY
            lease_state = rec.lease_state
        elif run_res.exit_code != 0:
            final_disp_state = DispatchState.FAILED
            rec = self.record_attempt(
                AttemptEvent(
                    event_id=str(uuid.uuid4()),
                    recorded_at_utc=finished_now,
                    campaign_id=claimed_disp.campaign_id,
                    task_id=claimed_disp.task_id,
                    attempt_id=claimed_disp.attempt_id,
                    provider=claimed_disp.provider,
                    model=claimed_disp.model,
                    kind=claimed_disp.kind,
                    outcome=Outcome.ERROR,
                    lease_id=claimed_disp.lease_id,
                    role=claimed_disp.role,
                    effort=claimed_disp.effort,
                    measurement_status=MeasurementStatus.MEASURED,
                    duration_sec=round(run_res.duration_sec, 3),
                    notes=f"exec exited with code {run_res.exit_code}",
                )
            )
            recorded_event_id = rec.event_id
            recorded_outcome = Outcome.ERROR
            lease_state = rec.lease_state
        else:
            final_disp_state = DispatchState.COMPLETED
            if on_zero == "accept":
                rec = self.record_attempt(
                    AttemptEvent(
                        event_id=str(uuid.uuid4()),
                        recorded_at_utc=finished_now,
                        campaign_id=claimed_disp.campaign_id,
                        task_id=claimed_disp.task_id,
                        attempt_id=claimed_disp.attempt_id,
                        provider=claimed_disp.provider,
                        model=claimed_disp.model,
                        kind=claimed_disp.kind,
                        outcome=Outcome.ACCEPTED,
                        lease_id=claimed_disp.lease_id,
                        role=claimed_disp.role,
                        effort=claimed_disp.effort,
                        measurement_status=MeasurementStatus.MEASURED,
                        duration_sec=round(run_res.duration_sec, 3),
                    )
                )
                recorded_event_id = rec.event_id
                recorded_outcome = Outcome.ACCEPTED
                lease_state = rec.lease_state
            elif claimed_disp.lease_id is not None:
                lease_state = self._store.mark_lease_pending_poll_release(
                    claimed_disp.lease_id,
                    campaign_id=claimed_disp.campaign_id,
                    task_id=claimed_disp.task_id,
                    attempt_id=claimed_disp.attempt_id,
                    provider=claimed_disp.provider,
                    completed_at_utc=finished_now,
                )

        final_disp = self._store.finish_dispatch(
            claimed_disp.dispatch_id,
            state=final_disp_state,
            exit_code=run_res.exit_code,
            duration_sec=run_res.duration_sec,
            finished_at_utc=finished_now,
        )
        return ExecResult(
            dispatch=final_disp,
            lease_state=lease_state,
            child_exit_code=run_res.exit_code,
            timed_out=run_res.timed_out,
            interrupted_signal=run_res.interrupted_signal,
            duration_sec=run_res.duration_sec,
            recorded_event_id=recorded_event_id,
            recorded_outcome=recorded_outcome,
            spawn_error=run_res.spawn_error,
        )

    def run_worker_dispatch(
        self,
        *,
        repo_root: Path,
        provider: WorkerProvider,
        mode: WorkerMode,
        task: str,
        dispatch_id: str | None = None,
        lease_id: str | None = None,
        owned_paths: Sequence[str] = (),
        read_paths: Sequence[str] = (),
        locked_test_paths: Sequence[str] = (),
        model: str | None = None,
        effort: str | None = None,
        gate_cmd: str | None = None,
        max_turns: int = 15,
        timeout_sec: float | None = None,
        strict_ignored: bool = False,
        strict_suppressions: bool = False,
        on_zero: Literal["defer", "accept"] = "defer",
        heartbeat_interval_override_sec: float | None = None,
    ) -> WorkerRunResult:
        if on_zero not in {"defer", "accept"}:
            raise InvalidInputError(f"Invalid on_zero policy: {on_zero!r}")
        if dispatch_id is None and lease_id is None:
            raise InvalidInputError("Either dispatch_id or lease_id is required")

        existing = self._store.get_dispatch(dispatch_id=dispatch_id, lease_id=lease_id)
        if provider == "pi":
            if existing.state is not DispatchState.PENDING:
                raise ExecPolicyError(f"Pi dispatch already {existing.state.value}")
            pi_model = pi_policy.resolve_model(existing.model)
            expected_provider, binary_name = pi_model.provider, "pi-runner"
        else:
            expected_provider, binary_name = _WORKER_PROVIDER_MAP[provider]
        if existing.provider is not expected_provider:
            raise InvalidInputError(
                f"Worker provider {provider!r} does not match dispatch {existing.dispatch_id!r} "
                f"provider {existing.provider.value!r}"
            )

        if existing.repo and Path(existing.repo).resolve() != repo_root.resolve():
            raise InvalidInputError("Dispatch repository mismatch")
        if (
            existing.privacy
            and self._config.effective_privacy(existing.privacy, repo_root) is not existing.privacy
        ):
            raise InvalidInputError("privacy_ineligible: execution policy changed")
        if provider == "pi":
            if existing.privacy not in {Privacy.PUBLIC, Privacy.PRIVATE}:
                raise InvalidInputError("privacy_ineligible: execution policy changed")
            if model not in (None, existing.model) or effort not in (None, existing.effort):
                raise InvalidInputError("Pi must use the routed model and effort")
            if existing.kind not in {TaskKind.IMPLEMENTATION, TaskKind.CODE_REVIEW}:
                raise InvalidInputError("Unsupported Pi dispatch kind")
            if (mode == "review") != (existing.kind is TaskKind.CODE_REVIEW):
                raise InvalidInputError("Pi worker mode does not match dispatch kind")
            if existing.harness_alias != binary_name or existing.role != pi_model.role:
                raise InvalidInputError("Invalid Pi dispatch binding")
            if mode == "review" and on_zero == "accept":
                raise InvalidInputError("Pi review requires manual verdict reconciliation")
            if mode == "review" and (owned_paths or locked_test_paths or gate_cmd):
                raise InvalidInputError("Pi review requires read paths only")
            if not dispatch_id or (mode == "implement" and (not owned_paths or not gate_cmd)):
                raise InvalidInputError("Pi implementation needs a dispatch, ownership and a trusted gate")
        elif read_paths:
            raise InvalidInputError("--read is only for Pi")
        binding = None
        if provider == "pi":
            binding = pi_policy.verify_dispatch(
                existing, self._config, repo_root, task, read_paths, self._state_dir, self._clock.now_utc()
            )
        allowed_bins = self._config.exec_allowed_binaries.get(existing.provider, ())
        with capture_signals() as cancellation:
            claimed_disp = existing
            lease_rec = None
            claimed = False

            def claim() -> None:
                nonlocal claimed_disp, lease_rec, claimed
                claimed_disp, lease_rec = self._store.claim_dispatch_for_exec(
                    dispatch_id=dispatch_id,
                    lease_id=lease_id,
                    cmd_basename=binary_name,
                    allowed_binaries=allowed_bins,
                    expected=existing if provider == "pi" else None,
                    now_utc=self._clock.now_utc(),
                )
                claimed = True

            if provider != "pi":
                claim()

            hb_interval: float | None = None
            hb_callback = None
            if lease_rec is not None:
                ttl_sec = max(1.0, (lease_rec.expires_at_utc - lease_rec.created_at_utc).total_seconds())
                hb_interval = (
                    heartbeat_interval_override_sec
                    if heartbeat_interval_override_sec is not None
                    else max(1.0, ttl_sec * self._config.exec_heartbeat_fraction)
                )
                extend_sec = min(MAX_LEASE_TTL_SEC, max(60, round(ttl_sec)))
                active_lease_id = lease_rec.lease_id

                def _renew() -> None:
                    self._store.renew_lease(active_lease_id, extend_sec=extend_sec, clock=self._clock)

                hb_callback = _renew

            resolved_model = (
                model if model is not None else _default_worker_model(provider, claimed_disp.model)
            )
            resolved_effort = effort if effort is not None else claimed_disp.effort

            try:
                worker_res = run_worker(
                    repo_root=repo_root,
                    state_dir=self._state_dir,
                    provider=provider,
                    mode=mode,
                    task=task,
                    owned_paths=owned_paths,
                    read_paths=read_paths,
                    cancellation=cancellation,
                    pi_config=self._config if provider == "pi" else None,
                    pi_task_id=claimed_disp.task_id,
                    pi_binding=binding,
                    pi_dispatch_id=claimed_disp.dispatch_id,
                    pi_claim=claim if provider == "pi" else None,
                    pi_privacy=claimed_disp.privacy or Privacy.PRIVATE,
                    locked_test_paths=locked_test_paths,
                    model=resolved_model,
                    effort=resolved_effort,
                    gate_cmd=gate_cmd,
                    max_turns=max_turns,
                    timeout_sec=timeout_sec,
                    strict_ignored=strict_ignored,
                    strict_suppressions=strict_suppressions,
                    heartbeat_interval_sec=hb_interval,
                    on_heartbeat=hb_callback,
                )
                if provider != "pi" or mode != "review" or cancellation.signum is not None:
                    worker_res = finalize_worker(worker_res, cancellation)
                if not claimed:
                    return replace(worker_res, dispatch_id=existing.dispatch_id)
            except Exception as exc:
                if not claimed:
                    raise
                fail_now = self._clock.now_utc()
                if claimed_disp.lease_id is not None:
                    self._store.cancel_lease(
                        claimed_disp.lease_id,
                        reason=f"worker setup failed: {_sanitize_error_diagnostic(str(exc), 128)}",
                        clock=self._clock,
                    )
                self._store.finish_dispatch(
                    claimed_disp.dispatch_id,
                    state=DispatchState.FAILED,
                    exit_code=None,
                    duration_sec=0.0,
                    finished_at_utc=fail_now,
                )
                raise

            finished_now = self._clock.now_utc()
            usage = worker_res.usage
            u_in = usage.input_tokens if usage is not None else None
            u_cached = usage.cached_input_tokens if usage is not None else None
            u_out = usage.output_tokens if usage is not None else None
            u_reason = usage.reasoning_tokens if usage is not None else None
            u_total = usage.total_tokens if usage is not None else None
            u_cost = usage.cost_usd if usage is not None else None

            lease_state: LeaseState | None = None
            recorded_event_id: str | None = None
            recorded_outcome: Outcome | None = None

            if worker_res.interrupted_signal is not None or worker_res.spawn_error is not None:
                interrupted = worker_res.interrupted_signal is not None
                final_disp_state = DispatchState.CANCELLED if interrupted else DispatchState.FAILED
                outcome = Outcome.CANCELLED if interrupted else Outcome.ERROR
                reason = (
                    f"worker interrupted by signal {worker_res.interrupted_signal}"
                    if interrupted
                    else f"worker spawn failed: {_sanitize_error_diagnostic(worker_res.spawn_error or '', 256)}"
                )
                if claimed_disp.lease_id is not None:
                    cancelled = self._store.cancel_lease(
                        claimed_disp.lease_id,
                        reason=reason[:128],
                        clock=self._clock,
                    )
                    lease_state = cancelled.state
                rec = self.record_attempt(
                    AttemptEvent(
                        event_id=str(uuid.uuid4()),
                        recorded_at_utc=finished_now,
                        campaign_id=claimed_disp.campaign_id,
                        task_id=claimed_disp.task_id,
                        attempt_id=claimed_disp.attempt_id,
                        provider=claimed_disp.provider,
                        model=claimed_disp.model,
                        kind=claimed_disp.kind,
                        outcome=outcome,
                        lease_id=claimed_disp.lease_id,
                        role=claimed_disp.role,
                        effort=claimed_disp.effort,
                        measurement_status=MeasurementStatus.MEASURED,
                        input_tokens=u_in,
                        cached_input_tokens=u_cached,
                        output_tokens=u_out,
                        reasoning_tokens=u_reason,
                        total_tokens=u_total,
                        duration_sec=round(worker_res.duration_sec, 3),
                        cost_usd=u_cost,
                        notes=reason,
                    )
                )
                recorded_event_id = rec.event_id
                recorded_outcome = outcome
                if rec.lease_state is not None:
                    lease_state = rec.lease_state
            elif worker_res.timed_out:
                final_disp_state = DispatchState.TIMED_OUT
                rec = self.record_attempt(
                    AttemptEvent(
                        event_id=str(uuid.uuid4()),
                        recorded_at_utc=finished_now,
                        campaign_id=claimed_disp.campaign_id,
                        task_id=claimed_disp.task_id,
                        attempt_id=claimed_disp.attempt_id,
                        provider=claimed_disp.provider,
                        model=claimed_disp.model,
                        kind=claimed_disp.kind,
                        outcome=Outcome.STALL_RETRY,
                        lease_id=claimed_disp.lease_id,
                        role=claimed_disp.role,
                        effort=claimed_disp.effort,
                        measurement_status=MeasurementStatus.MEASURED,
                        input_tokens=u_in,
                        cached_input_tokens=u_cached,
                        output_tokens=u_out,
                        reasoning_tokens=u_reason,
                        total_tokens=u_total,
                        duration_sec=round(worker_res.duration_sec, 3),
                        cost_usd=u_cost,
                        notes=(
                            f"worker timed out after {timeout_sec:.1f}s"
                            if timeout_sec
                            else "worker timed out"
                        ),
                    )
                )
                recorded_event_id = rec.event_id
                recorded_outcome = Outcome.STALL_RETRY
                lease_state = rec.lease_state
            elif worker_res.exit_code != 0:
                final_disp_state = DispatchState.FAILED
                rec = self.record_attempt(
                    AttemptEvent(
                        event_id=str(uuid.uuid4()),
                        recorded_at_utc=finished_now,
                        campaign_id=claimed_disp.campaign_id,
                        task_id=claimed_disp.task_id,
                        attempt_id=claimed_disp.attempt_id,
                        provider=claimed_disp.provider,
                        model=claimed_disp.model,
                        kind=claimed_disp.kind,
                        outcome=Outcome.ERROR,
                        lease_id=claimed_disp.lease_id,
                        role=claimed_disp.role,
                        effort=claimed_disp.effort,
                        measurement_status=MeasurementStatus.MEASURED,
                        input_tokens=u_in,
                        cached_input_tokens=u_cached,
                        output_tokens=u_out,
                        reasoning_tokens=u_reason,
                        total_tokens=u_total,
                        duration_sec=round(worker_res.duration_sec, 3),
                        cost_usd=u_cost,
                        notes=f"worker exited with code {worker_res.exit_code}",
                    )
                )
                recorded_event_id = rec.event_id
                recorded_outcome = Outcome.ERROR
                lease_state = rec.lease_state
            else:
                policy_failed = mode == "implement" and (
                    worker_res.check_result is None or not worker_res.check_result.ok
                )
                final_disp_state = DispatchState.FAILED if policy_failed else DispatchState.COMPLETED
                if on_zero == "accept" and not policy_failed:
                    rec = self.record_attempt(
                        AttemptEvent(
                            event_id=str(uuid.uuid4()),
                            recorded_at_utc=finished_now,
                            campaign_id=claimed_disp.campaign_id,
                            task_id=claimed_disp.task_id,
                            attempt_id=claimed_disp.attempt_id,
                            provider=claimed_disp.provider,
                            model=claimed_disp.model,
                            kind=claimed_disp.kind,
                            outcome=Outcome.ACCEPTED,
                            lease_id=claimed_disp.lease_id,
                            role=claimed_disp.role,
                            effort=claimed_disp.effort,
                            measurement_status=MeasurementStatus.MEASURED,
                            input_tokens=u_in,
                            cached_input_tokens=u_cached,
                            output_tokens=u_out,
                            reasoning_tokens=u_reason,
                            total_tokens=u_total,
                            duration_sec=round(worker_res.duration_sec, 3),
                            cost_usd=u_cost,
                        )
                    )
                    recorded_event_id = rec.event_id
                    recorded_outcome = Outcome.ACCEPTED
                    lease_state = rec.lease_state
                elif claimed_disp.lease_id is not None:
                    lease_state = self._store.mark_lease_pending_poll_release(
                        claimed_disp.lease_id,
                        campaign_id=claimed_disp.campaign_id,
                        task_id=claimed_disp.task_id,
                        attempt_id=claimed_disp.attempt_id,
                        provider=claimed_disp.provider,
                        completed_at_utc=finished_now,
                    )

            self._store.finish_dispatch(
                claimed_disp.dispatch_id,
                state=final_disp_state,
                exit_code=worker_res.exit_code,
                duration_sec=worker_res.duration_sec,
                finished_at_utc=finished_now,
                input_tokens=u_in,
                cached_input_tokens=u_cached,
                output_tokens=u_out,
                reasoning_tokens=u_reason,
                total_tokens=u_total,
                cost_usd=u_cost,
            )
            if provider == "pi" and mode == "review" and final_disp_state is DispatchState.COMPLETED:
                worker_res = finalize_worker(worker_res, cancellation)
                if worker_res.interrupted_signal is not None:
                    self._store.finish_dispatch(
                        claimed_disp.dispatch_id,
                        state=DispatchState.CANCELLED,
                        exit_code=worker_res.exit_code,
                        duration_sec=worker_res.duration_sec,
                        finished_at_utc=self._clock.now_utc(),
                        input_tokens=u_in,
                        cached_input_tokens=u_cached,
                        output_tokens=u_out,
                        reasoning_tokens=u_reason,
                        total_tokens=u_total,
                        cost_usd=u_cost,
                    )
            return replace(
                worker_res,
                dispatch_id=claimed_disp.dispatch_id,
                lease_state=lease_state.value if lease_state is not None else None,
                recorded_event_id=recorded_event_id,
                recorded_outcome=recorded_outcome.value if recorded_outcome is not None else None,
            )

    def renew_lease(self, lease_id: str, *, extend_sec: int = 1800) -> LeaseRecord:
        _validate_non_empty(lease_id, "lease_id")
        return self._store.renew_lease(lease_id, extend_sec=extend_sec, clock=self._clock)

    def cancel_lease(self, lease_id: str, *, reason: str) -> LeaseRecord:
        _validate_non_empty(lease_id, "lease_id")
        return self._store.cancel_lease(lease_id, reason=reason, clock=self._clock)

    def report(
        self,
        *,
        since: str | None = None,
        until: str | None = None,
        provider: Provider | None = None,
        campaign_id: str | None = None,
    ) -> ReportResult:
        now = self._clock.now_utc()
        since_dt = parse_since_window(since, now_utc=now)
        until_dt = parse_since_window(until, now_utc=now)
        return generate_report(
            self._state_dir / "telemetry",
            since_utc=since_dt,
            until_utc=until_dt,
            provider=provider,
            campaign_id=campaign_id,
            reserve_floor_bps=self._config.reserve_floor_bps,
        )
