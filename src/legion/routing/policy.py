"""Unified PolicyEngine for positive approval, operating profiles, provenance, and explainability."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from legion.config import AdapterConfig, LegionConfig, OperatingProfile
from legion.domain.models import AssuranceTier, Sensitivity, TaskKind
from legion.domain.taxonomy import (
    DEFAULT_VARIANT_VERSIONS,
    DeploymentSpec,
    ModelIdentity,
    ReviewIndependenceVerdict,
    evaluate_review_independence,
    ordered_variants_for_failover,
    resolve_canonical_model,
)
from legion.worker.adapters import WorkerMode, WorkerProvider
from legion.worker.capabilities import ShimOverlay, get_capabilities

_PROVIDER_NORMALIZE: dict[str, str] = {
    "prime": "prime-intellect",
    "prime-intellect": "prime-intellect",
    "openai": "openai",
    "google": "google",
    "anthropic": "anthropic",
    "local": "local",
    "openrouter": "openrouter",
}

_ADAPTER_TO_PROVIDER: dict[str, str] = {
    "prime": "prime-intellect",
    "codex": "openai",
    "agy": "google",
    "claude": "anthropic",
}


def normalize_provider_name(provider: str) -> str:
    return _PROVIDER_NORMALIZE.get(provider.strip().lower(), provider.strip().lower())


def adapter_provider_name(adapter: str) -> str:
    """Return the normalized inference provider a built-in adapter sends traffic to."""
    return _ADAPTER_TO_PROVIDER.get(adapter, normalize_provider_name(adapter))


@dataclass(frozen=True)
class CandidateExplain:
    adapter: str
    provider: str
    model: str
    deployment_id: str | None
    eligible: bool
    rejection_reasons: tuple[str, ...]
    concessions_exercised: tuple[str, ...] = ()
    review_verdict: ReviewIndependenceVerdict | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "adapter": self.adapter,
            "provider": self.provider,
            "model": self.model,
            "deployment_id": self.deployment_id,
            "eligible": self.eligible,
            "rejection_reasons": list(self.rejection_reasons),
            "concessions_exercised": list(self.concessions_exercised),
            "review_verdict": self.review_verdict.to_dict() if self.review_verdict is not None else None,
        }


@dataclass(frozen=True)
class ExplainTrace:
    profile: str
    profile_fingerprint: str
    assurance_tier: str
    kind: str
    sensitivity: str
    requires_shell: bool
    author_model: str | None
    candidates: tuple[CandidateExplain, ...]
    selected_model: str | None
    selected_adapter: str | None
    selected_provider: str | None
    concessions_available: tuple[str, ...]
    concessions_exercised: tuple[str, ...]
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "profile": self.profile,
            "profile_fingerprint": self.profile_fingerprint,
            "assurance_tier": self.assurance_tier,
            "kind": self.kind,
            "sensitivity": self.sensitivity,
            "requires_shell": self.requires_shell,
            "author_model": self.author_model,
            "candidates": [c.to_dict() for c in self.candidates],
            "selected_model": self.selected_model,
            "selected_adapter": self.selected_adapter,
            "selected_provider": self.selected_provider,
            "concessions_available": list(self.concessions_available),
            "concessions_exercised": list(self.concessions_exercised),
            "warnings": list(self.warnings),
        }


def check_adapter_and_model_policy(
    *,
    config: LegionConfig,
    profile: OperatingProfile,
    adapter_name: WorkerProvider | Literal["local"],
    mode: WorkerMode,
    raw_model: str | None,
    sensitivity: Sensitivity,
    assurance_tier: AssuranceTier,
    kind: TaskKind,
    requires_shell: bool,
    author_model: ModelIdentity | None = None,
    author_provider: str | None = None,
    deployment: DeploymentSpec | None = None,
    shims: tuple[ShimOverlay, ...] = (),
    egress_authorized: bool = False,
) -> CandidateExplain:
    """Single policy enforcement point shared by route, explain, and direct worker run.

    ``egress_authorized`` must only be set after LegionService has verified a human-authorized,
    unexpired, unrevoked, scope- and destination-bound egress record. It relaxes the sensitivity
    egress gate for that destination only; every other predicate still applies.
    """
    reasons: list[str] = []
    concessions_used: list[str] = []

    adapter_cfg = (
        config.adapters.get("local", AdapterConfig(name="local"))
        if adapter_name == "local"
        else config.get_adapter(adapter_name)
    )
    provider_name = (
        normalize_provider_name(deployment.provider)
        if deployment is not None
        else _ADAPTER_TO_PROVIDER.get(adapter_name, adapter_name)
    )

    # 1. Adapter enablement & mode check.
    if not adapter_cfg.enabled:
        reasons.append("ADAPTER_DISABLED")
    elif mode not in adapter_cfg.enabled_modes:
        reasons.append("ADAPTER_MODE_DISABLED")

    # 2. Profile adapter restrictions (narrow only).
    if adapter_name in profile.restrictions.excluded_adapters:
        reasons.append("PROFILE_ADAPTER_EXCLUDED")

    # 3. Canonical model resolution (fail closed on missing or unknown model identity).
    identity = resolve_canonical_model(raw_model) if raw_model is not None else None
    canonical_id = identity.model if identity is not None else (raw_model or "unresolved")
    if raw_model is None or identity is None:
        reasons.append("MODEL_UNRESOLVED")

    if identity:
        pin_key = f"{identity.family}.{identity.variant}" if identity.variant else identity.family
        pinned = adapter_cfg.version_pins.get(pin_key)
        if pinned and identity.version != pinned:
            reasons.append("MODEL_VERSION_PIN")
    if adapter_name == "prime" and canonical_id != "intellect-4":
        reasons.append("PRIME_MODEL_MISMATCH")

    # 4. Mandatory prohibitions (non-overridable; normalize aliases too).
    norm_prohibitions: set[str] = set()
    for p in config.mandatory_prohibitions:
        res_p = resolve_canonical_model(p)
        norm_prohibitions.add(res_p.model if res_p is not None else normalize_provider_name(p))
    if canonical_id in norm_prohibitions or provider_name in norm_prohibitions:
        reasons.append("MANDATORY_PROHIBITION")

    # 5. Positive approval checks (registry membership does NOT grant approval).
    approved_providers = {normalize_provider_name(p) for p in config.approvals.providers}
    if provider_name not in approved_providers:
        reasons.append("PROVIDER_UNAPPROVED")

    if canonical_id not in config.approvals.models:
        reasons.append("MODEL_UNAPPROVED")

    if deployment is not None:
        if deployment.deployment_id not in config.approvals.deployments:
            reasons.append("DEPLOYMENT_UNAPPROVED")
        cfg_dep = config.deployments.get(deployment.deployment_id)
        if cfg_dep is not None and (
            cfg_dep.model != canonical_id or normalize_provider_name(cfg_dep.provider) != provider_name
        ):
            reasons.append("DEPLOYMENT_MISMATCH")

    # 6. Profile allowlist restrictions (empty allowlist is fail-closed; never expands approvals).
    if profile.restrictions.allowed_providers is not None:
        prof_provs = {normalize_provider_name(p) for p in profile.restrictions.allowed_providers}
        if provider_name not in prof_provs:
            reasons.append("PROFILE_PROVIDER_RESTRICTED")

    if profile.restrictions.allowed_models is not None:
        prof_mods: set[str] = set()
        for m in profile.restrictions.allowed_models:
            res = resolve_canonical_model(m)
            prof_mods.add(res.model if res is not None else m)
        if canonical_id not in prof_mods:
            reasons.append("PROFILE_MODEL_RESTRICTED")

    # 7. Subscription entitlement check.
    if adapter_cfg.entitled_models is not None and canonical_id not in adapter_cfg.entitled_models:
        reasons.append("MODEL_UNENTITLED")

    # 8. Sensitivity / egress gate (profiles can NEVER override sensitivity; only verified human egress).
    sensitivity_reason: str | None = None
    if sensitivity is Sensitivity.LOCAL_ONLY and provider_name != "local":
        sensitivity_reason = "SENSITIVITY_LOCAL_ONLY"
    elif sensitivity is Sensitivity.IN_HOUSE and provider_name == "prime-intellect":
        sensitivity_reason = "SENSITIVITY_PRIME_FORBIDDEN"
    if sensitivity_reason is not None:
        if egress_authorized:
            concessions_used.append("exceptional_egress")
        else:
            reasons.append(sensitivity_reason)

    # 9. Shell capability check.
    if (
        adapter_name != "local"
        and requires_shell
        and mode == "implement"
        and not get_capabilities(adapter_name, canonical_id, mode, shims=shims).supports_implement_shell
    ):
        reasons.append("HEADLESS_SHELL_UNSUPPORTED")

    # 10. Composable provenance-aware review independence.
    verdict: ReviewIndependenceVerdict | None = None
    if identity is not None and kind in {TaskKind.CODE_REVIEW, TaskKind.ADVERSARIAL_REVIEW}:
        allow_same_family = assurance_tier in profile.concessions.allow_same_family_review
        defer_allowed = assurance_tier in profile.concessions.defer_independent_review
        verdict = evaluate_review_independence(
            author_model,
            identity,
            kind=kind,
            assurance_tier=assurance_tier,
            author_provider=author_provider,
            reviewer_provider=provider_name,
            allow_same_family=allow_same_family,
            defer_allowed=defer_allowed,
        )
        if verdict.exception_applied is not None:
            concessions_used.append(verdict.exception_applied)
        if not verdict.effective_required_met:
            reasons.extend(verdict.rejection_reasons)

    return CandidateExplain(
        adapter=adapter_name,
        provider=provider_name,
        model=canonical_id,
        deployment_id=deployment.deployment_id if deployment is not None else None,
        eligible=len(reasons) == 0,
        rejection_reasons=tuple(dict.fromkeys(reasons)),
        concessions_exercised=tuple(dict.fromkeys(concessions_used)),
        review_verdict=verdict,
    )


def select_model_in_family(
    *,
    config: LegionConfig,
    profile: OperatingProfile,
    adapter_name: WorkerProvider | Literal["local"],
    family: str,
    target_variant: str | None,
    variant_floor: str | None,
    variant_ceiling: str | None,
    assurance_tier: AssuranceTier,
    mode: WorkerMode,
    sensitivity: Sensitivity,
    kind: TaskKind,
    requires_shell: bool,
    author_model: ModelIdentity | None = None,
    author_provider: str | None = None,
    shims: tuple[ShimOverlay, ...] = (),
    egress_authorized: bool = False,
) -> tuple[CandidateExplain | None, tuple[CandidateExplain, ...]]:
    """Stage 1 (version) + Stage 2 (within-family bounded variant) failover."""
    allow_below = assurance_tier in profile.concessions.allow_below_variant_floor
    variants = ordered_variants_for_failover(
        family,
        target_variant,
        variant_floor=variant_floor,
        variant_ceiling=variant_ceiling,
        assurance_tier=assurance_tier,
        allow_below_floor=allow_below,
    )
    adapter_cfg = config.get_adapter(adapter_name)
    evaluated: list[CandidateExplain] = []
    chosen: CandidateExplain | None = None

    from legion.domain.taxonomy import DEFAULT_FAMILY_VARIANTS

    ladder = DEFAULT_FAMILY_VARIANTS.get(family, ())
    floor_idx = ladder.index(variant_floor) if variant_floor in ladder else len(ladder) - 1

    for variant in variants:
        versions = DEFAULT_VARIANT_VERSIONS.get((family, variant), ())
        pin_key = f"{family}.{variant}" if variant is not None else family
        pinned_ver = adapter_cfg.version_pins.get(pin_key)
        is_below_floor = variant is not None and variant in ladder and ladder.index(variant) > floor_idx
        for model_id in versions:
            ident = resolve_canonical_model(model_id)
            if pinned_ver is not None and ident is not None and ident.version != pinned_ver:
                continue
            cand = check_adapter_and_model_policy(
                config=config,
                profile=profile,
                adapter_name=adapter_name,
                mode=mode,
                raw_model=model_id,
                sensitivity=sensitivity,
                assurance_tier=assurance_tier,
                kind=kind,
                requires_shell=requires_shell,
                author_model=author_model,
                author_provider=author_provider,
                shims=shims,
                egress_authorized=egress_authorized,
            )
            if cand.eligible and is_below_floor and allow_below:
                cand = CandidateExplain(
                    adapter=cand.adapter,
                    provider=cand.provider,
                    model=cand.model,
                    deployment_id=cand.deployment_id,
                    eligible=True,
                    rejection_reasons=(),
                    concessions_exercised=(*cand.concessions_exercised, "allow_below_variant_floor"),
                    review_verdict=cand.review_verdict,
                )
            evaluated.append(cand)
            if cand.eligible and chosen is None:
                chosen = cand
                break
        if chosen is not None:
            break

    return chosen, tuple(evaluated)
