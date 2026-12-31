"""Synchronous, transport-neutral LegionService facade (shared seam for CLI and future M4 MCP)."""

from __future__ import annotations

import math
import os
import shutil
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any, Literal, Protocol

from legion.authorization import (
    EgressAuthorizationRecord,
    ReclassificationRecord,
    authorize_exceptional_egress,
    reclassify_sensitivity,
    revoke_egress_authorization,
    verify_egress_authorization,
)
from legion.config import LegionConfig, build_scratch_env, resolve_shims_dir
from legion.domain.errors import ExecPolicyError, InvalidInputError, QuotaPollError
from legion.domain.models import (
    BPS_SCALE,
    SCHEMA_VERSION,
    AssuranceTier,
    AttemptEvent,
    CandidateEvaluation,
    Clock,
    DispatchRecord,
    DispatchState,
    LeaseRecord,
    LeaseState,
    MeasurementStatus,
    ModelResolution,
    Outcome,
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
from legion.domain.taxonomy import resolve_canonical_model
from legion.exec.runner import run_subprocess
from legion.quota.agy import AgyPoller
from legion.quota.codex import CodexPoller
from legion.routing.constraints import requires_cross_provider
from legion.routing.policy import (
    CandidateExplain,
    ExplainTrace,
    adapter_provider_name,
    check_adapter_and_model_policy,
    normalize_provider_name,
    select_model_in_family,
)
from legion.state.store import MAX_LEASE_TTL_SEC, CoordStore, stricter_sensitivity
from legion.telemetry.logger import TelemetryLogger
from legion.telemetry.reporter import ReportResult, generate_report, parse_since_window
from legion.worker.adapters import WorkerMode, WorkerProvider
from legion.worker.capabilities import ShimOverlay, load_active_shims
from legion.worker.diagnostics import FailureClass, append_failure_event, classify_worker_failure
from legion.worker.evidence import NO_EVIDENCE, ReviewEvidence
from legion.worker.runner import WorkerRunResult, run_worker

_MAX_ERROR_DIAGNOSTIC_BYTES = 512

_WORKER_PROVIDER_MAP: dict[WorkerProvider, tuple[Provider, str]] = {
    "prime": (Provider.PRIME, "prime-agent"),
    "codex": (Provider.OPENAI, "codex"),
    "agy": (Provider.GOOGLE, "agy"),
    "claude": (Provider.ANTHROPIC, "claude"),
}


def _default_worker_model(provider: WorkerProvider, routed_model: str) -> str:
    if provider == "codex":
        return routed_model.removeprefix("openai/")
    if provider == "agy":
        return routed_model.removeprefix("google/")
    return routed_model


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
        shims_dir: Path | None = None,
        state_dir: Path,
        clock: Clock | None = None,
        agy_poller: QuotaPollerProtocol | None = None,
        codex_poller: QuotaPollerProtocol | None = None,
    ) -> None:
        self._config = config
        self._shims_dir = shims_dir or resolve_shims_dir()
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

    def get_campaign_sensitivity(self, campaign_id: str) -> Sensitivity | None:
        _validate_non_empty(campaign_id, "campaign_id")
        raw = self._store.get_campaign_sensitivity(campaign_id)
        return Sensitivity(raw) if raw is not None else None

    def reclassify_campaign_sensitivity(
        self,
        *,
        campaign_id: str,
        target: Sensitivity | str,
        reason: str,
        scope_paths: Sequence[Path] = (),
    ) -> ReclassificationRecord:
        _validate_non_empty(campaign_id, "campaign_id")
        try:
            norm_target = Sensitivity(target)
        except ValueError as exc:
            raise InvalidInputError(f"Invalid sensitivity tier: {target!r}") from exc
        stored = self._store.get_campaign_sensitivity(campaign_id)
        previous = Sensitivity(stored) if stored is not None else Sensitivity.LOCAL_ONLY
        rec = reclassify_sensitivity(
            state_dir=self._state_dir,
            campaign_id=campaign_id,
            previous=previous,
            target=norm_target,
            reason=reason,
            scope_paths=scope_paths,
            clock=self._clock,
        )
        self._store.set_campaign_sensitivity(
            campaign_id=campaign_id,
            sensitivity=norm_target.value,
            auth_id=rec.auth_id,
            now_utc=rec.recorded_at_utc,
        )
        return rec

    def authorize_egress(
        self,
        *,
        task_id: str,
        deployment_id: str,
        destination_provider: str,
        original_sensitivity: Sensitivity | str,
        scope_paths: Sequence[Path],
        reason: str,
        ttl_sec: int = 1800,
    ) -> EgressAuthorizationRecord:
        try:
            norm_sensitivity = Sensitivity(original_sensitivity)
        except ValueError as exc:
            raise InvalidInputError(f"Invalid sensitivity tier: {original_sensitivity!r}") from exc
        return authorize_exceptional_egress(
            state_dir=self._state_dir,
            task_id=task_id,
            deployment_id=deployment_id,
            destination_provider=normalize_provider_name(destination_provider),
            original_sensitivity=norm_sensitivity,
            scope_paths=scope_paths,
            reason=reason,
            ttl_sec=ttl_sec,
            clock=self._clock,
        )

    def revoke_egress(self, *, auth_id: str, reason: str) -> dict[str, Any]:
        return revoke_egress_authorization(
            state_dir=self._state_dir,
            auth_id=auth_id,
            reason=reason,
            clock=self._clock,
        )

    def _verify_egress_for_adapter(
        self,
        *,
        task_id: str,
        adapter: WorkerProvider | Literal["local"],
        sensitivity: Sensitivity,
        scope: Sequence[str],
    ) -> EgressAuthorizationRecord | None:
        if adapter == "local" or not scope:
            return None
        return verify_egress_authorization(
            state_dir=self._state_dir,
            task_id=task_id,
            deployment_id=adapter,
            scope_paths=[Path(p) for p in scope],
            destination_provider=adapter_provider_name(adapter),
            original_sensitivity=sensitivity,
            clock=self._clock,
        )

    def _requires_shell(self, request: RouteRequest) -> bool:
        return (
            request.requires_shell
            if request.requires_shell is not None
            else request.kind is TaskKind.IMPLEMENTATION
        )

    def route(self, request: RouteRequest) -> RouteDecision:
        return self._evaluate_candidates(request, [])

    def _evaluate_candidates(self, request: RouteRequest, trace: list[CandidateExplain]) -> RouteDecision:
        _validate_non_empty(request.campaign_id, "campaign_id")
        _validate_non_empty(request.task_id, "task_id")
        _validate_non_empty(request.attempt_id, "attempt_id")
        try:
            norm_sensitivity = Sensitivity(request.sensitivity)
            norm_kind = TaskKind(request.kind)
            norm_tier = AssuranceTier(request.assurance_tier)
        except ValueError as exc:
            raise InvalidInputError(f"Invalid routing enum value: {exc}") from exc

        stored_sens = self._store.check_and_bind_campaign_sensitivity(
            campaign_id=request.campaign_id,
            requested=norm_sensitivity.value,
            now_utc=self._clock.now_utc(),
            dry_run=request.dry_run,
        )
        norm_sensitivity = Sensitivity(
            stricter_sensitivity(stored_sens, norm_sensitivity.value) or norm_sensitivity.value
        )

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

        if (
            requires_cross_provider(norm_kind, norm_tier)
            and request.author_provider is None
            and request.author_model is None
            and request.author_dispatch_id is None
        ):
            raise InvalidInputError(
                f"author_provider, author_model, or author_dispatch_id is required for kind={norm_kind.value} at assurance_tier={norm_tier.value}"
            )

        profile = self._config.get_profile(request.profile)
        mode: WorkerMode = (
            "implement" if norm_kind in {TaskKind.IMPLEMENTATION, TaskKind.TEST_DESIGN} else "review"
        )
        strict_shell = self._requires_shell(request)
        resolved_author_raw = request.author_model
        resolved_author_prov = request.author_provider.value if request.author_provider is not None else None
        if request.author_dispatch_id is not None:
            author_disp = self._store.get_dispatch(dispatch_id=request.author_dispatch_id)
            resolved_author_raw = author_disp.model
            resolved_author_prov = author_disp.provider.value
        author_identity = resolve_canonical_model(resolved_author_raw)
        shims = load_active_shims(self._shims_dir)

        norm_req = replace(
            request,
            kind=norm_kind,
            sensitivity=norm_sensitivity,
            assurance_tier=norm_tier,
            profile=profile.name,
            profile_fingerprint=profile.fingerprint(),
            author_model=resolved_author_raw,
            author_provider=Provider(resolved_author_prov) if resolved_author_prov else None,
            requires_shell=strict_shell,
        )

        egress_auths: dict[str, EgressAuthorizationRecord] = {}

        def evaluate(adapter: WorkerProvider | Literal["local"], model: str) -> CandidateExplain:
            egress_rec = self._verify_egress_for_adapter(
                task_id=request.task_id,
                adapter=adapter,
                sensitivity=norm_sensitivity,
                scope=norm_req.egress_scope,
            )
            if egress_rec is not None:
                egress_auths[adapter] = egress_rec
            cand = check_adapter_and_model_policy(
                config=self._config,
                profile=profile,
                adapter_name=adapter,
                mode=mode,
                raw_model=model,
                sensitivity=norm_sensitivity,
                assurance_tier=norm_tier,
                kind=norm_kind,
                requires_shell=strict_shell,
                author_model=author_identity,
                author_provider=resolved_author_prov,
                shims=shims,
                egress_authorized=(egress_rec is not None),
            )
            if adapter != "prime" and self._store.get_active_cooldown(
                provider=cand.provider, now_utc=self._clock.now_utc()
            ):
                cand = replace(
                    cand, eligible=False, rejection_reasons=(*cand.rejection_reasons, "PROVIDER_COOLDOWN")
                )
            trace.append(cand)
            return cand

        warnings: list[str] = []

        local_only_egress_authorized = norm_sensitivity is Sensitivity.LOCAL_ONLY and any(
            self._verify_egress_for_adapter(
                task_id=request.task_id,
                adapter=cand_adapter,
                sensitivity=norm_sensitivity,
                scope=norm_req.egress_scope,
            )
            is not None
            for cand_adapter in ("prime", "agy", "codex")
        )

        # Non-metered fast paths: never poll cloud providers on local_only (unless verified egress) or eligible PRIME-first.
        if norm_sensitivity is Sensitivity.LOCAL_ONLY and not local_only_egress_authorized:
            resolution = self._config.resolve_model(Provider.LOCAL, norm_kind, norm_tier)
            local_reasons = list(evaluate("local", resolution.model).rejection_reasons)
            if requires_cross_provider(norm_kind, norm_tier) and norm_req.author_provider is Provider.LOCAL:
                local_reasons.append("LOCAL_ONLY_SELF_REVIEW_BLOCKED")
                trace[-1] = replace(trace[-1], eligible=False, rejection_reasons=tuple(local_reasons))
            if local_reasons:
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
                    warnings=tuple(local_reasons),
                )
            dispatch_id, replayed = self._store.admit_non_metered_dispatch(
                request=norm_req,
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

        prime_egress = (
            self._verify_egress_for_adapter(
                task_id=request.task_id,
                adapter="prime",
                sensitivity=norm_sensitivity,
                scope=norm_req.egress_scope,
            )
            if norm_sensitivity is not Sensitivity.NONSENSITIVE and norm_req.egress_scope
            else None
        )
        if (
            (norm_sensitivity is Sensitivity.NONSENSITIVE or prime_egress is not None)
            and norm_kind is TaskKind.IMPLEMENTATION
            and request.allow_prime
        ):
            prime_res = self._config.resolve_model(Provider.PRIME, norm_kind, norm_tier)
            prime_policy = evaluate("prime", prime_res.model)
            if not prime_policy.eligible:
                warnings.append(
                    f"PRIME_POLICY_EXCLUDED: {','.join(prime_policy.rejection_reasons)}; falling back"
                )
            else:
                prime_cfg = self._config.get_adapter("prime")
                dispatch_id, replayed, prime_warn = self._store.admit_prime_dispatch_atomically(
                    request=norm_req,
                    resolution=prime_res,
                    max_concurrent_sessions=prime_cfg.max_concurrent_sessions,
                    clock=self._clock,
                )
                if prime_warn is not None:
                    trace[-1] = replace(prime_policy, eligible=False, rejection_reasons=(prime_warn,))
                    warnings.append(prime_warn)
                else:
                    if dispatch_id is not None and not request.dry_run and prime_egress is not None:
                        self._store.set_dispatch_egress_auth(dispatch_id, prime_egress.auth_id)
                    return RouteDecision(
                        decision="SELECTED",
                        campaign_id=request.campaign_id,
                        task_id=request.task_id,
                        attempt_id=request.attempt_id,
                        lease_id=None,
                        lease_replayed=replayed,
                        selected=prime_res,
                        selected_score=None,
                        selected_pace_ratio=None,
                        candidates={},
                        warnings=(
                            (
                                f"EXCEPTIONAL_EGRESS: routed to PRIME under {prime_egress.auth_id}"
                                if prime_egress is not None
                                else "PRIME_FIRST: routed nonsensitive implementation to PRIME without cloud lease"
                            ),
                        ),
                        dispatch_id=dispatch_id,
                    )

        # Evaluate policy eligibility for metered providers BEFORE polling quota or admitting leases.
        metered_policy: dict[QuotaProvider, CandidateExplain] = {}
        metered_adapter_map: dict[QuotaProvider, WorkerProvider] = {
            QuotaProvider.GOOGLE: "agy",
            QuotaProvider.OPENAI: "codex",
        }
        resolutions: dict[QuotaProvider, ModelResolution] = {}
        eligible_metered: list[QuotaProvider] = []
        for qprov, adapter_name in metered_adapter_map.items():
            cand_res = self._config.resolve_model(Provider(qprov.value), norm_kind, norm_tier)
            cpol = evaluate(adapter_name, cand_res.model)
            identity = resolve_canonical_model(cand_res.model)
            if identity and not cpol.eligible and "PROVIDER_COOLDOWN" not in cpol.rejection_reasons:
                fallback, _ = select_model_in_family(
                    config=self._config,
                    profile=profile,
                    adapter_name=adapter_name,
                    family=identity.family,
                    target_variant=identity.variant,
                    variant_floor=identity.variant,
                    variant_ceiling=identity.variant,
                    assurance_tier=norm_tier,
                    mode=mode,
                    sensitivity=norm_sensitivity,
                    kind=norm_kind,
                    requires_shell=strict_shell,
                    author_model=author_identity,
                    author_provider=resolved_author_prov,
                    shims=shims,
                    egress_authorized=(adapter_name in egress_auths),
                )
                if fallback:
                    cpol = fallback
                    trace[-1] = cpol
                    cand_res = replace(
                        cand_res, model=f"{qprov.value}/{cpol.model}", harness_alias=cpol.model
                    )
            resolutions[qprov] = cand_res
            metered_policy[qprov] = cpol
            if cpol.eligible:
                eligible_metered.append(qprov)
            else:
                warnings.append(f"{qprov.value}: excluded by policy ({','.join(cpol.rejection_reasons)})")

        if not eligible_metered:
            rejected_evals = {
                qp: CandidateEvaluation(
                    provider=qp,
                    eligible=False,
                    excluded_reasons=metered_policy[qp].rejection_reasons,
                    score=None,
                    pace_ratio=None,
                    used_wk_bps=None,
                    used_5h_bps=None,
                    inflight_wk_bps=0,
                    inflight_5h_bps=0,
                    active_leases=0,
                    projected_rem_wk_bps=None,
                    projected_used_5h_bps=None,
                )
                for qp in (QuotaProvider.GOOGLE, QuotaProvider.OPENAI)
            }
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
                candidates=rejected_evals,
                warnings=tuple(warnings),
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

        # Poll only policy-eligible cloud providers OUTSIDE the SQLite admission transaction.
        poll_sensitivity = (
            Sensitivity.IN_HOUSE
            if norm_sensitivity is Sensitivity.LOCAL_ONLY and local_only_egress_authorized
            else norm_sensitivity
        )
        quota_res = self.get_quota(
            providers=tuple(eligible_metered),
            sensitivity=poll_sensitivity,
            refresh=request.refresh,
        )
        warnings.extend(quota_res.warnings)

        norm_req = replace(norm_req, est_tokens=est_tokens, est_5h_bps=req_5h_bps, est_wk_bps=req_wk_bps)
        winner, lease, dispatch_id, replayed, evaluations = self._store.admit_route_atomically(
            resolutions=resolutions,
            excluded={q: c.rejection_reasons for q, c in metered_policy.items() if not c.eligible},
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

        win_adapter = metered_adapter_map[winner]
        if dispatch_id is not None and not request.dry_run and win_adapter in egress_auths:
            self._store.set_dispatch_egress_auth(dispatch_id, egress_auths[win_adapter].auth_id)

        selected_model = resolutions[winner]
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

    def _record_finished(self, dispatch: DispatchRecord, outcome: Outcome, notes: str | None) -> RecordResult:
        return self.record_attempt(
            AttemptEvent(
                event_id=str(uuid.uuid4()),
                recorded_at_utc=dispatch.finished_at_utc or self._clock.now_utc(),
                campaign_id=dispatch.campaign_id,
                task_id=dispatch.task_id,
                attempt_id=dispatch.attempt_id,
                provider=dispatch.provider,
                model=dispatch.model,
                kind=dispatch.kind,
                outcome=outcome,
                lease_id=dispatch.lease_id,
                role=dispatch.role,
                effort=dispatch.effort,
                measurement_status=MeasurementStatus.MEASURED,
                input_tokens=dispatch.input_tokens,
                cached_input_tokens=dispatch.cached_input_tokens,
                output_tokens=dispatch.output_tokens,
                reasoning_tokens=dispatch.reasoning_tokens,
                total_tokens=dispatch.total_tokens,
                cost_usd=dispatch.cost_usd,
                duration_sec=round(dispatch.duration_sec, 3) if dispatch.duration_sec is not None else None,
                notes=notes,
            )
        )

    def _revalidate(
        self, d: DispatchRecord, adapter: WorkerProvider | Literal["local"]
    ) -> tuple[ShimOverlay, ...]:
        if (
            not d.profile
            or not d.profile_fingerprint
            or not d.sensitivity
            or not d.assurance_tier
            or d.requires_shell is None
        ):
            raise ExecPolicyError("Missing dispatch policy context; route again")
        shims = load_active_shims(self._shims_dir)
        profile = self._config.get_profile(d.profile)
        mode: WorkerMode = (
            "implement" if d.kind in {TaskKind.IMPLEMENTATION, TaskKind.TEST_DESIGN} else "review"
        )
        stored_camp = self._store.get_campaign_sensitivity(d.campaign_id)
        effective_sens = Sensitivity(stricter_sensitivity(d.sensitivity, stored_camp) or d.sensitivity)
        egress_rec = self._verify_egress_for_adapter(
            task_id=d.task_id,
            adapter=adapter,
            sensitivity=effective_sens,
            scope=d.egress_scope,
        )
        if d.egress_auth_id is not None and (egress_rec is None or egress_rec.auth_id != d.egress_auth_id):
            raise ExecPolicyError(
                "Dispatch exceptional egress authorization is no longer valid (revoked, expired, or scope mutated)"
            )
        pol = check_adapter_and_model_policy(
            config=self._config,
            profile=profile,
            adapter_name=adapter,
            mode=mode,
            raw_model=d.model,
            sensitivity=effective_sens,
            assurance_tier=AssuranceTier(d.assurance_tier),
            kind=d.kind,
            requires_shell=d.requires_shell,
            author_model=resolve_canonical_model(d.author_model),
            author_provider=d.author_provider,
            shims=shims,
            egress_authorized=(egress_rec is not None),
        )
        if not pol.eligible:
            raise ExecPolicyError(f"Dispatch blocked by live policy: {','.join(pol.rejection_reasons)}")
        if profile.fingerprint() != d.profile_fingerprint:
            raise ExecPolicyError("Dispatch profile changed; route again")
        if self._store.get_active_cooldown(provider=pol.provider, now_utc=self._clock.now_utc()):
            raise ExecPolicyError("Provider cooldown active")
        return shims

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
        allowed_bins = self._config.allowed_binaries_for(target_disp.provider)
        adapter: WorkerProvider | Literal["local"] = next(
            (a for a, (p, _) in _WORKER_PROVIDER_MAP.items() if p == target_disp.provider), "local"
        )
        self._revalidate(target_disp, adapter)
        configured = self._config.get_adapter(adapter).executable
        if not configured:
            if adapter == "local":
                raise ExecPolicyError("Local execution requires a configured executable")
            configured = _WORKER_PROVIDER_MAP[adapter][1]
        for index, arg in enumerate(cmd[1:], start=1):
            if arg in ("-m", "--model") or arg.startswith("--model="):
                raw = (
                    arg.partition("=")[2]
                    if "=" in arg
                    else (cmd[index + 1] if index + 1 < len(cmd) else None)
                )
                if resolve_canonical_model(raw) != resolve_canonical_model(target_disp.model):
                    raise ExecPolicyError("Command model conflicts with routed dispatch")
        actual = shutil.which(cmd[0])
        expected = shutil.which(configured)
        if not actual or not expected or Path(actual).resolve() != Path(expected).resolve():
            raise ExecPolicyError("Command does not match configured adapter executable")
        cmd = (str(Path(expected).absolute()), *cmd[1:])
        cmd_basename = Path(expected).name

        claimed_disp, lease_rec = self._store.claim_dispatch_for_exec(
            dispatch_id=target_disp.dispatch_id,
            lease_id=lease_id,
            cmd_basename=cmd_basename,
            allowed_binaries=allowed_bins,
            now_utc=self._clock.now_utc(),
        )

        hb_interval: float | None = None
        hb_callback = None
        active_dispatch_id = claimed_disp.dispatch_id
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
                self._store.heartbeat_dispatch(active_dispatch_id, now_utc=self._clock.now_utc())

            hb_callback = _renew
        else:
            hb_interval = (
                heartbeat_interval_override_sec if heartbeat_interval_override_sec is not None else 60.0
            )

            def _heartbeat_only() -> None:
                self._store.heartbeat_dispatch(active_dispatch_id, now_utc=self._clock.now_utc())

            hb_callback = _heartbeat_only

        scratch_env = build_scratch_env(self._config, repo_path=cwd)
        child_env = {**os.environ, **scratch_env} if scratch_env else None
        run_res = run_subprocess(
            cmd,
            cwd=cwd,
            env=child_env,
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
        notes: str | None = None

        if run_res.interrupted_signal is not None:
            final_disp_state = DispatchState.CANCELLED
            if claimed_disp.lease_id is not None:
                cancelled = self._store.cancel_lease(
                    claimed_disp.lease_id,
                    reason=f"exec interrupted by signal {run_res.interrupted_signal}",
                    clock=self._clock,
                )
                lease_state = cancelled.state
            notes = f"exec interrupted by signal {run_res.interrupted_signal}"
            recorded_outcome = Outcome.CANCELLED
        elif run_res.spawn_error is not None:
            final_disp_state = DispatchState.FAILED
            if claimed_disp.lease_id is not None:
                cancelled = self._store.cancel_lease(
                    claimed_disp.lease_id,
                    reason=f"exec spawn failed: {_sanitize_error_diagnostic(run_res.spawn_error, 128)}",
                    clock=self._clock,
                )
                lease_state = cancelled.state
            notes = f"exec spawn failed: {_sanitize_error_diagnostic(run_res.spawn_error, 256)}"
            recorded_outcome = Outcome.ERROR
        elif run_res.timed_out:
            final_disp_state = DispatchState.TIMED_OUT
            notes = f"exec timed out after {timeout_sec:.1f}s" if timeout_sec else "exec timed out"
            recorded_outcome = Outcome.STALL_RETRY
        elif run_res.exit_code != 0:
            final_disp_state = DispatchState.FAILED
            notes = f"exec exited with code {run_res.exit_code}"
            recorded_outcome = Outcome.ERROR
        else:
            final_disp_state = DispatchState.COMPLETED
            if on_zero == "accept":
                recorded_outcome = Outcome.ACCEPTED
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
        if recorded_outcome is not None:
            rec = self._record_finished(final_disp, recorded_outcome, notes)
            recorded_event_id = rec.event_id
            lease_state = rec.lease_state or lease_state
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
        evidence: ReviewEvidence = NO_EVIDENCE,
        dispatch_id: str | None = None,
        lease_id: str | None = None,
        owned_paths: Sequence[str] = (),
        locked_test_paths: Sequence[str] = (),
        model: str | None = None,
        effort: str | None = None,
        gate_cmd: str | None = None,
        max_turns: int | None = None,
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

        expected_provider, binary_name = _WORKER_PROVIDER_MAP[provider]
        existing = self._store.get_dispatch(dispatch_id=dispatch_id, lease_id=lease_id)
        if existing.provider is not expected_provider:
            raise InvalidInputError(
                f"Worker provider {provider!r} does not match dispatch {existing.dispatch_id!r} "
                f"provider {existing.provider.value!r}"
            )
        expected_mode: WorkerMode = (
            "implement" if existing.kind in {TaskKind.IMPLEMENTATION, TaskKind.TEST_DESIGN} else "review"
        )
        if mode != expected_mode:
            raise InvalidInputError(
                f"Worker mode {mode!r} does not match dispatch {existing.dispatch_id!r} kind {existing.kind.value!r}"
            )
        if model is not None:
            req_ident = resolve_canonical_model(model)
            disp_ident = resolve_canonical_model(existing.model)
            if req_ident is None or disp_ident is None or req_ident.model != disp_ident.model:
                raise InvalidInputError(
                    f"Model override {model!r} conflicts with routed dispatch model {existing.model!r}"
                )
        shims = self._revalidate(existing, provider)
        binary_name = Path(self._config.get_adapter(provider).executable or binary_name).name
        allowed_bins = self._config.exec_allowed_binaries.get(existing.provider, ())
        evidence.validate(repo_root, mode)
        claimed_disp, lease_rec = self._store.claim_dispatch_for_exec(
            dispatch_id=dispatch_id,
            lease_id=lease_id,
            cmd_basename=binary_name,
            allowed_binaries=allowed_bins,
            now_utc=self._clock.now_utc(),
        )

        hb_interval: float | None = None
        hb_callback = None
        active_dispatch_id = claimed_disp.dispatch_id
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
                self._store.heartbeat_dispatch(active_dispatch_id, now_utc=self._clock.now_utc())

            hb_callback = _renew
        else:
            hb_interval = (
                heartbeat_interval_override_sec if heartbeat_interval_override_sec is not None else 60.0
            )

            def _heartbeat_only() -> None:
                self._store.heartbeat_dispatch(active_dispatch_id, now_utc=self._clock.now_utc())

            hb_callback = _heartbeat_only

        resolved_model = model if model is not None else _default_worker_model(provider, claimed_disp.model)
        resolved_effort = effort if effort is not None else claimed_disp.effort

        scratch_env = build_scratch_env(self._config, repo_path=repo_root)
        try:
            worker_res = run_worker(
                adapter=self._config.get_adapter(provider),
                shims=shims,
                repo_root=repo_root,
                state_dir=self._state_dir,
                provider=provider,
                mode=mode,
                task=task,
                evidence=evidence,
                owned_paths=owned_paths,
                locked_test_paths=locked_test_paths,
                model=resolved_model,
                effort=resolved_effort,
                gate_cmd=gate_cmd,
                max_turns=max_turns,
                timeout_sec=timeout_sec,
                strict_ignored=strict_ignored,
                strict_suppressions=strict_suppressions,
                extra_env=scratch_env,
                heartbeat_interval_sec=hb_interval,
                on_heartbeat=hb_callback,
            )
        except Exception as exc:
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
        notes: str | None = None

        if worker_res.spawn_error is not None:
            final_disp_state = DispatchState.FAILED
            if claimed_disp.lease_id is not None:
                cancelled = self._store.cancel_lease(
                    claimed_disp.lease_id,
                    reason=f"worker spawn failed: {_sanitize_error_diagnostic(worker_res.spawn_error, 128)}",
                    clock=self._clock,
                )
                lease_state = cancelled.state
            notes = f"worker spawn failed: {_sanitize_error_diagnostic(worker_res.spawn_error, 256)}"
            recorded_outcome = Outcome.ERROR
        elif worker_res.timed_out:
            final_disp_state = DispatchState.TIMED_OUT
            notes = f"worker timed out after {timeout_sec:.1f}s" if timeout_sec else "worker timed out"
            recorded_outcome = Outcome.STALL_RETRY
        elif worker_res.exit_code != 0:
            final_disp_state = DispatchState.FAILED
            notes = f"worker exited with code {worker_res.exit_code}"
            recorded_outcome = Outcome.ERROR
        else:
            policy_failed = mode == "implement" and (
                worker_res.check_result is None or not worker_res.check_result.ok
            )
            final_disp_state = DispatchState.FAILED if policy_failed else DispatchState.COMPLETED
            if on_zero == "accept" and not policy_failed:
                recorded_outcome = Outcome.ACCEPTED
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

        if recorded_outcome is not None:
            rec = self._record_finished(final_disp, recorded_outcome, notes)
            recorded_event_id = rec.event_id
            lease_state = rec.lease_state or lease_state
        # Diagnostics are best effort once the dispatch is terminal.
        if (
            worker_res.spawn_error is not None
            or worker_res.timed_out
            or worker_res.exit_code != 0
            or (mode == "implement" and (worker_res.check_result is None or not worker_res.check_result.ok))
        ):
            try:
                stdout_txt = (
                    Path(worker_res.stdout_log).read_text(encoding="utf-8", errors="replace")
                    if Path(worker_res.stdout_log).is_file()
                    else ""
                )
                stderr_txt = (
                    Path(worker_res.stderr_log).read_text(encoding="utf-8", errors="replace")
                    if Path(worker_res.stderr_log).is_file()
                    else ""
                )
                diag = classify_worker_failure(
                    provider=provider,
                    model=resolved_model or claimed_disp.model,
                    mode=mode,
                    exit_code=worker_res.exit_code,
                    timed_out=worker_res.timed_out,
                    spawn_error=worker_res.spawn_error,
                    stdout_text=stdout_txt,
                    stderr_text=stderr_txt,
                    policy_violation=(
                        mode == "implement"
                        and worker_res.exit_code == 0
                        and (worker_res.check_result is None or not worker_res.check_result.ok)
                    ),
                )
                if diag is not None:
                    append_failure_event(
                        self._state_dir,
                        diag.to_record(
                            event_id=str(uuid.uuid4()),
                            recorded_at_utc=finished_now,
                            campaign_id=claimed_disp.campaign_id,
                            task_id=claimed_disp.task_id,
                        ),
                    )
                    if diag.failure_class is FailureClass.RATE_LIMIT_429:
                        acfg = self._config.get_adapter(provider)
                        prov_key = "prime-intellect" if provider == "prime" else claimed_disp.provider.value
                        self._store.record_provider_cooldown(
                            provider=prov_key,
                            model=diag.model,
                            cooldown_sec=acfg.rate_limit_cooldown_sec,
                            reason="HTTP 429 rate limit",
                            now_utc=finished_now,
                        )
            except OSError:
                pass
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

    def list_sessions(self) -> dict[str, Any]:
        return self._store.list_active_sessions(self._clock.now_utc())

    def explain_route(
        self,
        *,
        request: RouteRequest | None = None,
        kind: TaskKind = TaskKind.IMPLEMENTATION,
        sensitivity: Sensitivity = Sensitivity.NONSENSITIVE,
        assurance_tier: AssuranceTier = AssuranceTier.STANDARD,
        profile_name: str | None = None,
        author_model_raw: str | None = None,
        author_dispatch_id: str | None = None,
        author_provider: str | None = None,
        requires_shell: bool | None = None,
        allow_prime: bool = True,
    ) -> ExplainTrace:
        req = request or RouteRequest(
            "explain",
            "explain",
            uuid.uuid4().hex,
            kind,
            sensitivity,
            assurance_tier,
            profile=profile_name,
            author_model=author_model_raw,
            author_dispatch_id=author_dispatch_id,
            author_provider=Provider(author_provider) if author_provider else None,
            requires_shell=requires_shell,
            allow_prime=allow_prime,
        )
        candidates: list[CandidateExplain] = []
        decision = self._evaluate_candidates(replace(req, dry_run=True), candidates)
        profile = self._config.get_profile(req.profile)
        kind, sensitivity, assurance_tier = req.kind, req.sensitivity, req.assurance_tier
        req_shell = self._requires_shell(req)
        author_identity = resolve_canonical_model(
            self._store.get_dispatch(dispatch_id=req.author_dispatch_id).model
            if req.author_dispatch_id
            else req.author_model
        )
        for i, cand in enumerate(candidates):
            if cand.provider in ("google", "openai"):
                ev = decision.candidates.get(QuotaProvider(cand.provider))
                if ev and not ev.eligible:
                    candidates[i] = replace(cand, eligible=False, rejection_reasons=ev.excluded_reasons)
        selected = next(
            (
                c
                for c in candidates
                if decision.selected
                and c.provider == normalize_provider_name(decision.selected.provider.value)
            ),
            None,
        )

        if selected and selected.provider in ("google", "openai") and kind is TaskKind.IMPLEMENTATION:
            selected_eval = decision.candidates.get(QuotaProvider(selected.provider))
            if (
                selected_eval
                and selected_eval.projected_rem_wk_bps is not None
                and selected_eval.projected_rem_wk_bps <= self._config.reserve_floor_bps
            ):
                selected = replace(
                    selected,
                    concessions_exercised=(*selected.concessions_exercised, "allow_reserve_floor_bypass"),
                )
        concessions_avail: list[str] = []
        if assurance_tier in profile.concessions.allow_below_variant_floor:
            concessions_avail.append("allow_below_variant_floor")
        if assurance_tier in profile.concessions.allow_same_family_review:
            concessions_avail.append("allow_same_family_review")
        if assurance_tier in profile.concessions.allow_reserve_floor_bypass:
            concessions_avail.append("allow_reserve_floor_bypass")
        if assurance_tier in profile.concessions.defer_independent_review:
            concessions_avail.append("defer_independent_review")

        return ExplainTrace(
            profile=profile.name,
            profile_fingerprint=profile.fingerprint(),
            assurance_tier=assurance_tier.value,
            kind=kind.value,
            sensitivity=sensitivity.value,
            requires_shell=req_shell,
            author_model=author_identity.model if author_identity is not None else None,
            candidates=tuple(candidates),
            selected_model=selected.model if selected is not None else None,
            selected_adapter=selected.adapter if selected is not None else None,
            selected_provider=selected.provider if selected is not None else None,
            warnings=decision.warnings,
            concessions_available=tuple(concessions_avail),
            concessions_exercised=selected.concessions_exercised if selected is not None else (),
        )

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
