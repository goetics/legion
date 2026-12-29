"""Pure pace-ratio soft scoring and deterministic provider selection (zero I/O)."""

from __future__ import annotations

from datetime import datetime

from legion.config import LegionConfig
from legion.domain.models import (
    BPS_SCALE,
    CandidateEvaluation,
    ProviderQuotaSnapshot,
    QuotaProvider,
    RouteRequest,
)
from legion.routing.constraints import InflightLoad, evaluate_hard_constraints

_WEEK_SECONDS = 7.0 * 86400.0
_MIN_FRAC_WEEK = 0.05
_MAX_PACE_RATIO = 2.0


def compute_pace_ratio(
    *,
    projected_rem_wk_bps: int,
    reset_wk_at_utc: datetime | None,
    now_utc: datetime,
) -> float:
    if reset_wk_at_utc is None:
        frac_week_rem = 1.0
    else:
        rem_sec = (reset_wk_at_utc - now_utc).total_seconds()
        frac_week_rem = min(1.0, max(_MIN_FRAC_WEEK, rem_sec / _WEEK_SECONDS))
    rem_fraction = projected_rem_wk_bps / float(BPS_SCALE)
    return min(_MAX_PACE_RATIO, rem_fraction / max(_MIN_FRAC_WEEK, frac_week_rem))


def evaluate_and_select(
    *,
    excluded: dict[QuotaProvider, tuple[str, ...]] | None = None,
    request: RouteRequest,
    snapshots: dict[QuotaProvider, ProviderQuotaSnapshot | None],
    inflight_by_provider: dict[QuotaProvider, InflightLoad],
    est_tokens: int,
    req_5h_bps: int,
    req_wk_bps: int,
    now_utc: datetime,
    config: LegionConfig,
) -> tuple[QuotaProvider | None, dict[QuotaProvider, CandidateEvaluation]]:
    evaluations: dict[QuotaProvider, CandidateEvaluation] = {}
    eligible_candidates: list[CandidateEvaluation] = []

    for provider in (QuotaProvider.GOOGLE, QuotaProvider.OPENAI):
        snap = snapshots.get(provider)
        inflight = inflight_by_provider.get(provider, InflightLoad())
        eligible, reasons, proj_rem_wk_bps, proj_used_5h_bps = evaluate_hard_constraints(
            provider=provider,
            request=request,
            snapshot=snap,
            inflight=inflight,
            est_tokens=est_tokens,
            req_5h_bps=req_5h_bps,
            req_wk_bps=req_wk_bps,
            config=config,
        )

        score: float | None = None
        pace_ratio: float | None = None
        if excluded and provider in excluded:
            eligible = False
            reasons = excluded[provider]
        if eligible and proj_rem_wk_bps is not None:
            reset_wk = snap.reset_wk_at_utc if snap is not None else None
            pace_ratio = compute_pace_ratio(
                projected_rem_wk_bps=proj_rem_wk_bps,
                reset_wk_at_utc=reset_wk,
                now_utc=now_utc,
            )
            score = pace_ratio
            if (
                provider is QuotaProvider.GOOGLE
                and pace_ratio >= config.drip_feed_min_pace
                and proj_used_5h_bps is not None
                and proj_used_5h_bps < config.drip_feed_max_5h_bps
            ):
                score += config.drip_feed_bonus
            score += config.affinity_bonus(provider, request.kind)
            score -= config.concurrency_penalty * inflight.active_leases

        ev = CandidateEvaluation(
            provider=provider,
            eligible=eligible,
            excluded_reasons=reasons,
            score=score,
            pace_ratio=pace_ratio,
            used_wk_bps=snap.used_wk_bps if snap is not None else None,
            used_5h_bps=snap.used_5h_bps if snap is not None else None,
            inflight_wk_bps=inflight.inflight_wk_bps,
            inflight_5h_bps=inflight.inflight_5h_bps,
            active_leases=inflight.active_leases,
            projected_rem_wk_bps=proj_rem_wk_bps,
            projected_used_5h_bps=proj_used_5h_bps,
        )
        evaluations[provider] = ev
        if eligible:
            eligible_candidates.append(ev)

    if not eligible_candidates:
        return None, evaluations

    preferences = config.get_profile(request.profile).preferences
    order = preferences.preferred_adapters

    def rank(provider: QuotaProvider) -> int:
        adapter = "agy" if provider is QuotaProvider.GOOGLE else "codex"
        return order.index(adapter) if adapter in order else len(order)

    winner = min(
        eligible_candidates,
        key=lambda c: (
            rank(c.provider),
            -(c.projected_rem_wk_bps or 0) if preferences.budget_mode == "tight" else 0,
            -round(c.score if c.score is not None else -1e9, 6),
            -(c.projected_rem_wk_bps if c.projected_rem_wk_bps is not None else -1),
            c.provider.value,
        ),
    )
    return winner.provider, evaluations
