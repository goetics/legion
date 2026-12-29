"""Canonical model taxonomy, 3-valued provenance comparison, and composable review predicates."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Literal

from legion.domain.models import AssuranceTier, TaskKind

Relation = Literal["same", "different", "unknown"]


class ModelStatus(StrEnum):
    ACTIVE = "active"
    DEPRECATED = "deprecated"
    RETIRED = "retired"


class ReviewDisposition(StrEnum):
    COMPLIANT_INDEPENDENT = "COMPLIANT_INDEPENDENT"
    AUTHORIZED_EXCEPTION = "AUTHORIZED_EXCEPTION"
    PROVISIONAL_DEFERRED = "PROVISIONAL_DEFERRED"
    UNSATISFIED = "UNSATISFIED"
    EXPLICITLY_WAIVED = "EXPLICITLY_WAIVED"


@dataclass(frozen=True)
class ModelIdentity:
    """Intrinsic model identity and training provenance (never includes inference provider)."""

    model: str
    vendor: str
    family: str
    variant: str | None
    version: str
    lineage: str | None = None
    base_model: str | None = None
    status: ModelStatus = ModelStatus.ACTIVE
    aliases: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "vendor": self.vendor,
            "family": self.family,
            "variant": self.variant,
            "version": self.version,
            "lineage": self.lineage,
            "base_model": self.base_model,
            "status": self.status.value,
        }


@dataclass(frozen=True)
class DeploymentSpec:
    """Inference access and deployment binding referencing a canonical model."""

    deployment_id: str
    model: str
    provider: str
    provider_model_id: str
    gateway: str | None = None
    pinned: bool = True
    egress_class: str = "external_provider"
    host: str | None = None
    runtime: str | None = None
    quantization: str | None = None
    revision: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "deployment_id": self.deployment_id,
            "model": self.model,
            "provider": self.provider,
            "provider_model_id": self.provider_model_id,
            "gateway": self.gateway,
            "pinned": self.pinned,
            "egress_class": self.egress_class,
            "host": self.host,
            "runtime": self.runtime,
            "quantization": self.quantization,
            "revision": self.revision,
        }


@dataclass(frozen=True)
class AdapterState:
    """Separately tracked operational states for a Legion worker adapter."""

    name: str
    supported: bool
    detected: bool
    executable: str | None
    configured: bool
    enabled: bool
    enabled_modes: tuple[str, ...]
    authenticated: bool | None = None
    available: bool = False
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "supported": self.supported,
            "detected": self.detected,
            "executable": self.executable,
            "configured": self.configured,
            "enabled": self.enabled,
            "enabled_modes": list(self.enabled_modes),
            "authenticated": self.authenticated,
            "available": self.available,
            "warnings": list(self.warnings),
        }


@dataclass(frozen=True)
class ProvenanceComparison:
    """Three-valued comparison across all independent taxonomy dimensions."""

    vendor: Relation
    family: Relation
    variant: Relation
    version: Relation
    model: Relation
    lineage: Relation
    base_model: Relation
    provider: Relation

    def relation_for(self, dimension: str) -> Relation:
        if dimension == "vendor":
            return self.vendor
        if dimension == "family":
            return self.family
        if dimension == "variant":
            return self.variant
        if dimension == "version":
            return self.version
        if dimension == "model":
            return self.model
        if dimension == "lineage":
            return self.lineage
        if dimension == "base_model":
            return self.base_model
        if dimension == "provider":
            return self.provider
        raise ValueError(f"Unknown taxonomy dimension: {dimension!r}")

    def to_dict(self) -> dict[str, str]:
        return {
            "vendor": self.vendor,
            "family": self.family,
            "variant": self.variant,
            "version": self.version,
            "model": self.model,
            "lineage": self.lineage,
            "base_model": self.base_model,
            "provider": self.provider,
        }


def compare_field(left: str | None, right: str | None) -> Relation:
    if left is None or right is None:
        return "unknown"
    return "same" if left == right else "different"


def compare_provenance(
    author: ModelIdentity | None,
    reviewer: ModelIdentity,
    *,
    author_provider: str | None = None,
    reviewer_provider: str | None = None,
) -> ProvenanceComparison:
    """Compare author and reviewer across all dimensions without inferring unknown provenance."""
    if author is None:
        return ProvenanceComparison(
            vendor="unknown",
            family="unknown",
            variant="unknown",
            version="unknown",
            model="unknown",
            lineage="unknown",
            base_model="unknown",
            provider=compare_field(author_provider, reviewer_provider),
        )
    return ProvenanceComparison(
        vendor=compare_field(author.vendor, reviewer.vendor),
        family=compare_field(author.family, reviewer.family),
        variant=compare_field(author.variant, reviewer.variant),
        version=compare_field(author.version, reviewer.version),
        model=compare_field(author.model, reviewer.model),
        lineage=compare_field(author.lineage, reviewer.lineage),
        base_model=compare_field(author.base_model, reviewer.base_model),
        provider=compare_field(author_provider, reviewer_provider),
    )


@dataclass(frozen=True)
class ReviewPredicate:
    """Single composable predicate over a taxonomy dimension."""

    op: Literal["different", "not_same", "verified_different"]
    dimension: Literal["vendor", "family", "variant", "version", "model", "lineage", "base_model"]

    def evaluate(self, cmp: ProvenanceComparison) -> bool:
        rel = cmp.relation_for(self.dimension)
        if self.op in {"different", "verified_different"}:
            return rel == "different"
        # not_same: blocks known shared provenance ("same"), allows "different" or "unknown".
        return rel != "same"

    def code(self) -> str:
        return f"{self.op}({self.dimension})"


@dataclass(frozen=True)
class ReviewIndependenceVerdict:
    comparison: ProvenanceComparison
    required_results: dict[str, bool]
    preferred_results: dict[str, bool]
    raw_required_met: bool
    effective_required_met: bool
    preferred_met: bool
    disposition: ReviewDisposition
    exception_applied: str | None = None
    rejection_reasons: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "comparison": self.comparison.to_dict(),
            "required_results": dict(self.required_results),
            "preferred_results": dict(self.preferred_results),
            "raw_required_met": self.raw_required_met,
            "effective_required_met": self.effective_required_met,
            "preferred_met": self.preferred_met,
            "disposition": self.disposition.value,
            "exception_applied": self.exception_applied,
            "rejection_reasons": list(self.rejection_reasons),
        }


def default_review_predicates(
    kind: TaskKind,
    assurance_tier: AssuranceTier,
) -> tuple[tuple[ReviewPredicate, ...], tuple[ReviewPredicate, ...]]:
    """Return (required_predicates, preferred_predicates) for a review task."""
    if kind is TaskKind.ADVERSARIAL_REVIEW or (
        kind is TaskKind.CODE_REVIEW and assurance_tier is AssuranceTier.HIGH_ASSURANCE
    ):
        required: tuple[ReviewPredicate, ...] = (
            ReviewPredicate("different", "family"),
            ReviewPredicate("not_same", "lineage"),
            ReviewPredicate("not_same", "base_model"),
            ReviewPredicate("different", "model"),
        )
        preferred: tuple[ReviewPredicate, ...] = (ReviewPredicate("verified_different", "lineage"),)
        return required, preferred
    if kind is TaskKind.CODE_REVIEW:
        required = (
            ReviewPredicate("not_same", "model"),
            ReviewPredicate("not_same", "lineage"),
            ReviewPredicate("not_same", "base_model"),
        )
        preferred = (
            ReviewPredicate("different", "family"),
            ReviewPredicate("verified_different", "lineage"),
        )
        return required, preferred
    return (), ()


def evaluate_review_independence(
    author: ModelIdentity | None,
    reviewer: ModelIdentity,
    *,
    kind: TaskKind,
    assurance_tier: AssuranceTier,
    author_provider: str | None = None,
    reviewer_provider: str | None = None,
    allow_same_family: bool = False,
    defer_allowed: bool = False,
) -> ReviewIndependenceVerdict:
    """Evaluate factual predicates and narrow exception semantics without rewriting facts."""
    cmp = compare_provenance(
        author,
        reviewer,
        author_provider=author_provider,
        reviewer_provider=reviewer_provider,
    )
    required, preferred = default_review_predicates(kind, assurance_tier)
    req_results = {pred.code(): pred.evaluate(cmp) for pred in required}
    pref_results = {pred.code(): pred.evaluate(cmp) for pred in preferred}

    raw_required_met = all(req_results.values())
    preferred_met = all(pref_results.values()) if pref_results else True

    # Anti-spoofing invariant: same canonical model across different providers/runners
    # never satisfies model/family/lineage diversity.
    reasons: list[str] = []
    exception_applied: str | None = None
    effective_required_met = True

    for pred in required:
        passed = req_results[pred.code()]
        if passed:
            continue
        rel = cmp.relation_for(pred.dimension)
        # Narrow exception: allow_same_family relaxes ONLY different(family) when family == "same"
        # and NEVER waives lineage, base_model, distinct model, or unknown author identity.
        if allow_same_family and pred.dimension == "family" and pred.op == "different" and rel == "same":
            exception_applied = "allow_same_family_review"
            continue

        effective_required_met = False
        if rel == "unknown":
            reasons.append("REVIEW_IDENTITY_UNKNOWN")
        elif pred.dimension == "lineage":
            reasons.append("REVIEW_LINEAGE_SHARED")
        elif pred.dimension == "base_model":
            reasons.append("REVIEW_BASE_MODEL_SHARED")
        elif pred.dimension == "family":
            reasons.append("REVIEW_FAMILY_SAME")
        elif pred.dimension == "model":
            reasons.append("REVIEW_MODEL_SAME")
        else:
            reasons.append(f"REVIEW_{pred.dimension.upper()}_FAILED")

    # Legacy provider-only author (author is None, author_provider supplied):
    # never grant COMPLIANT_INDEPENDENT when author model identity is unknown.
    if author is None and author_provider is not None and required:
        raw_required_met = False
        effective_required_met = False
        if "REVIEW_IDENTITY_UNKNOWN" not in reasons:
            reasons.append("REVIEW_IDENTITY_UNKNOWN")

    if raw_required_met:
        disposition = ReviewDisposition.COMPLIANT_INDEPENDENT
    elif effective_required_met and exception_applied is not None:
        disposition = ReviewDisposition.AUTHORIZED_EXCEPTION
    elif defer_allowed:
        disposition = ReviewDisposition.PROVISIONAL_DEFERRED
    else:
        disposition = ReviewDisposition.UNSATISFIED

    return ReviewIndependenceVerdict(
        comparison=cmp,
        required_results=req_results,
        preferred_results=pref_results,
        raw_required_met=raw_required_met,
        effective_required_met=effective_required_met,
        preferred_met=preferred_met,
        disposition=disposition,
        exception_applied=exception_applied,
        rejection_reasons=tuple(dict.fromkeys(reasons)),
    )


DEFAULT_MODEL_REGISTRY: dict[str, ModelIdentity] = {
    entry.model: entry
    for entry in (
        ModelIdentity(
            "gpt-6.3-astra",
            "openai",
            "gpt",
            "astra",
            "6.3",
            aliases=("openai/gpt-6.3-astra", "gpt-astra-6.3"),
        ),
        ModelIdentity(
            "gpt-6.2-astra",
            "openai",
            "gpt",
            "astra",
            "6.2",
            status=ModelStatus.DEPRECATED,
            aliases=("openai/gpt-6.2-astra",),
        ),
        ModelIdentity(
            "gpt-6-astra",
            "openai",
            "gpt",
            "astra",
            "6",
            status=ModelStatus.DEPRECATED,
            aliases=("openai/gpt-6-astra",),
        ),
        ModelIdentity(
            "gpt-6.2-sol", "openai", "gpt", "sol", "6.2", aliases=("openai/gpt-6.2-sol", "gpt-sol-6.2")
        ),
        ModelIdentity(
            "gpt-6.1-sol",
            "openai",
            "gpt",
            "sol",
            "6.1",
            status=ModelStatus.DEPRECATED,
            aliases=("openai/gpt-6.1-sol",),
        ),
        ModelIdentity(
            "gpt-6-sol",
            "openai",
            "gpt",
            "sol",
            "6",
            status=ModelStatus.DEPRECATED,
            aliases=("openai/gpt-6-sol",),
        ),
        ModelIdentity(
            "gpt-6.1-terra",
            "openai",
            "gpt",
            "terra",
            "6.1",
            aliases=("openai/gpt-6.1-terra", "gpt-terra-6.1"),
        ),
        ModelIdentity(
            "gpt-6-luna", "openai", "gpt", "luna", "6", aliases=("openai/gpt-6-luna", "gpt-luna-6")
        ),
        ModelIdentity(
            "claude-fable-5.6", "anthropic", "claude", "fable", "5.6", aliases=("anthropic/claude-fable-5.6",)
        ),
        ModelIdentity(
            "claude-opus-5.6",
            "anthropic",
            "claude",
            "opus",
            "5.6",
            aliases=("anthropic/claude-opus-5.6", "claude-opus-5-6"),
        ),
        ModelIdentity(
            "claude-opus-5.5",
            "anthropic",
            "claude",
            "opus",
            "5.5",
            aliases=("anthropic/claude-opus-5.5", "claude-opus-5-5"),
        ),
        ModelIdentity(
            "claude-opus-5",
            "anthropic",
            "claude",
            "opus",
            "5",
            status=ModelStatus.DEPRECATED,
            aliases=("anthropic/claude-opus-5",),
        ),
        ModelIdentity(
            "claude-opus-4.8",
            "anthropic",
            "claude",
            "opus",
            "4.8",
            status=ModelStatus.DEPRECATED,
            aliases=("anthropic/claude-opus-4.8", "claude-opus-4-8"),
        ),
        ModelIdentity(
            "claude-sonnet-5.6",
            "anthropic",
            "claude",
            "sonnet",
            "5.6",
            aliases=("anthropic/claude-sonnet-5.6", "claude-sonnet-5-6"),
        ),
        ModelIdentity(
            "claude-sonnet-5.5",
            "anthropic",
            "claude",
            "sonnet",
            "5.5",
            aliases=("anthropic/claude-sonnet-5.5", "claude-sonnet-5-5"),
        ),
        ModelIdentity(
            "claude-sonnet-5",
            "anthropic",
            "claude",
            "sonnet",
            "5",
            status=ModelStatus.DEPRECATED,
            aliases=("anthropic/claude-sonnet-5",),
        ),
        ModelIdentity(
            "claude-haiku-5.5",
            "anthropic",
            "claude",
            "haiku",
            "5.5",
            aliases=("anthropic/claude-haiku-5.5", "claude-haiku-5-5"),
        ),
        ModelIdentity(
            "gemini-4-carbon",
            "google",
            "gemini",
            "carbon",
            "4",
            aliases=("google/gemini-4-carbon", "gemini-carbon-4"),
        ),
        ModelIdentity(
            "gemini-4-neon",
            "google",
            "gemini",
            "neon",
            "4",
            aliases=("google/gemini-4-neon", "gemini-neon-4"),
        ),
        ModelIdentity(
            "gemini-4-helium",
            "google",
            "gemini",
            "helium",
            "4",
            aliases=("google/gemini-4-helium", "gemini-helium-4"),
        ),
        ModelIdentity(
            "gemini-4-hydrogen",
            "google",
            "gemini",
            "hydrogen",
            "4",
            aliases=("google/gemini-4-hydrogen", "gemini-hydrogen-4"),
        ),
        ModelIdentity(
            "gemini-3.8-flash", "google", "gemini", "flash", "3.8", aliases=("google/gemini-3.8-flash",)
        ),
        ModelIdentity(
            "intellect-4",
            "prime-intellect",
            "intellect",
            None,
            "4",
            lineage="deepseek",
            base_model="deepseek-v4-flash-base",
        ),
        ModelIdentity(
            "deepseek-v4.1-flash-1214",
            "deepseek",
            "deepseek",
            "flash",
            "4.1-1214",
            lineage="deepseek",
            base_model="deepseek-v4-flash-base",
            aliases=("deepseek/deepseek-v4.1-flash-1214",),
        ),
        ModelIdentity(
            "deepseek-v4-pro-0813",
            "deepseek",
            "deepseek",
            "pro",
            "4-0813",
            lineage="deepseek",
            aliases=("deepseek/deepseek-v4-pro-0813",),
        ),
        ModelIdentity(
            "nemotron-3-nano-30b-a3b",
            "nvidia",
            "nemotron",
            "nano",
            "3",
            lineage="nemotron",
            base_model="nemotron-3-nano-30b-a3b-base",
            aliases=("nvidia/nemotron-3-nano-30b-a3b",),
        ),
        ModelIdentity(
            "qwen4-35b-a3b",
            "qwen",
            "qwen",
            None,
            "4-35b-a3b",
            lineage="qwen",
            aliases=("qwen/qwen4-35b-a3b",),
        ),
        ModelIdentity(
            "granite-4.2-8b",
            "ibm",
            "granite",
            None,
            "4.2-8b",
            lineage="granite",
            aliases=("ibm-granite/granite-4.2-8b",),
        ),
    )
}

DEFAULT_ALIAS_INDEX: dict[str, str] = {
    alias: entry.model for entry in DEFAULT_MODEL_REGISTRY.values() for alias in entry.aliases
}

# Ordered highest -> lowest capability variants per family.
DEFAULT_FAMILY_VARIANTS: dict[str, tuple[str, ...]] = {
    "gpt": ("astra", "sol", "terra", "luna"),
    "claude": ("fable", "opus", "sonnet", "haiku"),
    "gemini": ("carbon", "neon", "helium", "hydrogen"),
    "deepseek": ("pro", "flash"),
    "nemotron": ("nano",),
    "intellect": (),
    "qwen": (),
    "granite": (),
}

# Ordered newest -> oldest canonical models per (family, variant).
DEFAULT_VARIANT_VERSIONS: dict[tuple[str, str | None], tuple[str, ...]] = {
    ("gpt", "astra"): ("gpt-6.3-astra", "gpt-6.2-astra", "gpt-6-astra"),
    ("gpt", "sol"): ("gpt-6.2-sol", "gpt-6.1-sol", "gpt-6-sol"),
    ("gpt", "terra"): ("gpt-6.1-terra",),
    ("gpt", "luna"): ("gpt-6-luna",),
    ("claude", "fable"): ("claude-fable-5.6",),
    ("claude", "opus"): ("claude-opus-5.6", "claude-opus-5.5", "claude-opus-5", "claude-opus-4.8"),
    ("claude", "sonnet"): ("claude-sonnet-5.6", "claude-sonnet-5.5", "claude-sonnet-5"),
    ("claude", "haiku"): ("claude-haiku-5.5",),
    ("gemini", "carbon"): ("gemini-4-carbon",),
    ("gemini", "neon"): ("gemini-4-neon",),
    ("gemini", "helium"): ("gemini-4-helium",),
    ("gemini", "hydrogen"): ("gemini-4-hydrogen",),
    ("deepseek", "pro"): ("deepseek-v4-pro-0813",),
    ("deepseek", "flash"): ("deepseek-v4.1-flash-1214",),
    ("nemotron", "nano"): ("nemotron-3-nano-30b-a3b",),
    ("intellect", None): ("intellect-4",),
    ("qwen", None): ("qwen4-35b-a3b",),
    ("granite", None): ("granite-4.2-8b",),
}


def resolve_canonical_model(
    raw_id: str | None,
    *,
    registry: dict[str, ModelIdentity] | None = None,
    alias_index: dict[str, str] | None = None,
) -> ModelIdentity | None:
    """Resolve a canonical ID or known alias to its ModelIdentity (returns None if unknown)."""
    if not raw_id:
        return None
    reg = registry if registry is not None else DEFAULT_MODEL_REGISTRY
    aliases = alias_index if alias_index is not None else DEFAULT_ALIAS_INDEX
    cleaned = raw_id.strip()
    if cleaned in reg:
        return reg[cleaned]
    canonical = aliases.get(cleaned)
    if canonical is not None:
        return reg.get(canonical)
    return None


def ordered_variants_for_failover(
    family: str,
    target_variant: str | None,
    *,
    variant_floor: str | None = None,
    variant_ceiling: str | None = None,
    assurance_tier: AssuranceTier = AssuranceTier.STANDARD,
    allow_below_floor: bool = False,
) -> tuple[str | None, ...]:
    """Return ordered variants for Stage 1+2 failover respecting floor/ceiling and direction."""
    ladder = DEFAULT_FAMILY_VARIANTS.get(family, ())
    if not ladder or target_variant is None:
        return (target_variant,)
    if target_variant not in ladder:
        return (target_variant,)

    target_idx = ladder.index(target_variant)
    if variant_ceiling is not None and variant_ceiling not in ladder:
        raise ValueError(f"Unknown variant_ceiling {variant_ceiling!r} for family {family!r}")
    if variant_floor is not None and variant_floor not in ladder:
        raise ValueError(f"Unknown variant_floor {variant_floor!r} for family {family!r}")
    ceil_idx = ladder.index(variant_ceiling) if variant_ceiling is not None else 0
    floor_idx = ladder.index(variant_floor) if variant_floor is not None else len(ladder) - 1
    if ceil_idx > floor_idx:
        raise ValueError(
            f"variant_ceiling {variant_ceiling!r} cannot be ranked below variant_floor {variant_floor!r}"
        )
    if allow_below_floor:
        floor_idx = len(ladder) - 1

    lower_candidates = [ladder[i] for i in range(target_idx + 1, floor_idx + 1) if i >= ceil_idx]
    higher_candidates = [ladder[i] for i in range(target_idx - 1, ceil_idx - 1, -1) if i <= floor_idx]

    ordered: list[str | None] = []
    if ceil_idx <= target_idx <= floor_idx:
        ordered.append(target_variant)
    if assurance_tier is AssuranceTier.HIGH_ASSURANCE:
        ordered.extend(higher_candidates)
        ordered.extend(lower_candidates)
    else:
        ordered.extend(lower_candidates)
        ordered.extend(higher_candidates)
    return tuple(ordered)
