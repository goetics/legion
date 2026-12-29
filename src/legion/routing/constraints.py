"""Pure integer-basis-point hard constraints filter (zero I/O)."""

from __future__ import annotations

from dataclasses import dataclass

from legion.config import LegionConfig
from legion.domain.models import (
    BPS_SCALE,
    AssuranceTier,
    ProviderQuotaSnapshot,
    QuotaProvider,
    QuotaStatus,
    RouteRequest,
    TaskKind,
)


@dataclass(frozen=True)
class InflightLoad:
    active_leases: int = 0
    inflight_5h_bps: int = 0
    inflight_wk_bps: int = 0


def requires_cross_provider(kind: TaskKind, assurance_tier: AssuranceTier) -> bool:
    return kind is TaskKind.ADVERSARIAL_REVIEW or (
        kind is TaskKind.CODE_REVIEW and assurance_tier is AssuranceTier.HIGH_ASSURANCE
    )


def evaluate_hard_constraints(
    *,
    provider: QuotaProvider,
    request: RouteRequest,
    snapshot: ProviderQuotaSnapshot | None,
    inflight: InflightLoad,
    est_tokens: int,
    req_5h_bps: int,
    req_wk_bps: int,
    config: LegionConfig,
) -> tuple[bool, tuple[str, ...], int | None, int | None]:
    """Return (eligible, excluded_reasons, projected_rem_wk_bps, projected_used_5h_bps)."""
    reasons: list[str] = []

    # 1. Cross-provider review invariant (checked regardless of quota state).
    if (
        requires_cross_provider(request.kind, request.assurance_tier)
        and request.author_provider is not None
        and request.author_provider.value == provider.value
    ):
        reasons.append("CROSS_PROVIDER_REVIEW_INVARIANT")

    # 2. Context window guard (OpenAI 350k token ceiling).
    if provider is QuotaProvider.OPENAI and est_tokens > config.openai_max_tokens:
        reasons.append("OPENAI_CONTEXT_WINDOW_GUARD")

    # 3. Availability check before quota arithmetic.
    if snapshot is None or snapshot.status is QuotaStatus.UNAVAILABLE or snapshot.used_wk_bps is None:
        reasons.append("QUOTA_UNAVAILABLE")
        return False, tuple(reasons), None, None

    # 4. Exact integer-bps projected weekly quota & reserve floor.
    proj_used_wk_bps = snapshot.used_wk_bps + inflight.inflight_wk_bps + req_wk_bps
    proj_rem_wk_bps = max(0, BPS_SCALE - proj_used_wk_bps)
    if proj_rem_wk_bps <= 0:
        reasons.append("WEEKLY_EXHAUSTED")
    elif (
        request.kind is TaskKind.IMPLEMENTATION
        and proj_rem_wk_bps <= config.reserve_floor_bps
        and request.assurance_tier
        not in config.get_profile(request.profile).concessions.allow_reserve_floor_bypass
    ):
        reasons.append("WEEKLY_RESERVE_FLOOR")

    # 5. Google 5-hour cliff guard.
    proj_used_5h_bps: int | None = None
    if provider is QuotaProvider.GOOGLE:
        if snapshot.used_5h_bps is None:
            reasons.append("GOOGLE_5H_UNAVAILABLE")
        else:
            proj_used_5h_bps = snapshot.used_5h_bps + inflight.inflight_5h_bps + req_5h_bps
            if proj_used_5h_bps >= config.google_5h_cliff_bps:
                reasons.append("GOOGLE_5H_CLIFF_GUARD")

    return len(reasons) == 0, tuple(reasons), proj_rem_wk_bps, proj_used_5h_bps
