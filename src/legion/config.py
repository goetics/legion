"""Configuration loader, validated model catalog, and XDG state directory resolution."""

from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import tempfile
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from legion.domain.errors import ConfigError, InvalidInputError
from legion.domain.models import AssuranceTier, ModelResolution, Provider, QuotaProvider, TaskKind
from legion.domain.taxonomy import (
    DeploymentSpec,
    resolve_canonical_model,
)

CATALOG_REVISION = "roles.toml@2026-12-16"
GeminiRoutingMode = Literal["direct_first", "direct_only", "openrouter_only"]


def validate_gemini_routing_mode(value: object) -> GeminiRoutingMode:
    if value == "direct_first":
        return "direct_first"
    if value == "direct_only":
        return "direct_only"
    if value == "openrouter_only":
        return "openrouter_only"
    raise ConfigError("Gemini routing_mode must be direct_first, direct_only, or openrouter_only")


_DEFAULT_EST_TOKENS: dict[TaskKind, int] = {
    TaskKind.IMPLEMENTATION: 80_000,
    TaskKind.ADVERSARIAL_REVIEW: 120_000,
    TaskKind.CODE_REVIEW: 60_000,
    TaskKind.TEST_DESIGN: 60_000,
    TaskKind.ARCHITECTURE: 100_000,
}

_DEFAULT_EST_WK_BPS: dict[TaskKind, int] = {
    TaskKind.IMPLEMENTATION: 150,
    TaskKind.ADVERSARIAL_REVIEW: 200,
    TaskKind.CODE_REVIEW: 100,
    TaskKind.TEST_DESIGN: 100,
    TaskKind.ARCHITECTURE: 150,
}

_DEFAULT_EST_5H_BPS: dict[TaskKind, int] = {
    TaskKind.IMPLEMENTATION: 400,
    TaskKind.ADVERSARIAL_REVIEW: 500,
    TaskKind.CODE_REVIEW: 250,
    TaskKind.TEST_DESIGN: 250,
    TaskKind.ARCHITECTURE: 400,
}

_DEFAULT_AFFINITY: dict[tuple[QuotaProvider, TaskKind], float] = {
    (QuotaProvider.GOOGLE, TaskKind.ARCHITECTURE): 0.05,
    (QuotaProvider.GOOGLE, TaskKind.IMPLEMENTATION): 0.02,
    (QuotaProvider.OPENAI, TaskKind.ADVERSARIAL_REVIEW): 0.05,
    (QuotaProvider.OPENAI, TaskKind.CODE_REVIEW): 0.03,
    (QuotaProvider.OPENAI, TaskKind.TEST_DESIGN): 0.03,
}

_DEFAULT_EXEC_ALLOWED_BINARIES: dict[Provider, tuple[str, ...]] = {
    Provider.PRIME: ("prime-agent",),
    Provider.OPENAI: ("codex",),
    Provider.GOOGLE: ("agy",),
    Provider.LOCAL: (),
    Provider.ANTHROPIC: ("claude",),
}


def _default_model_resolution(
    provider: Provider,
    kind: TaskKind,
    assurance_tier: AssuranceTier,
) -> ModelResolution:
    if provider is Provider.ANTHROPIC:
        raise InvalidInputError("Routing does not select anthropic; run it with `legion worker run`")
    if provider is Provider.LOCAL:
        return ModelResolution(
            role="local_bounded",
            provider=Provider.LOCAL,
            model="qwen4-35b-a3b",
            harness_alias="qwen4-35b-a3b",
            effort="low",
            catalog_revision=CATALOG_REVISION,
        )
    if provider is Provider.PRIME:
        return ModelResolution(
            role="legion_prime_worker",
            provider=Provider.PRIME,
            model="intellect-4",
            harness_alias="prime-agent",
            effort="medium",
            catalog_revision=CATALOG_REVISION,
        )
    if provider is Provider.GOOGLE:
        if kind in {TaskKind.ARCHITECTURE, TaskKind.ADVERSARIAL_REVIEW}:
            effort = "high"
            role = (
                "legion_adversarial_reviewer" if kind is TaskKind.ADVERSARIAL_REVIEW else "legion_architect"
            )
            return ModelResolution(
                role=role,
                provider=Provider.GOOGLE,
                model="google/gemini-4-carbon",
                harness_alias="Gemini Carbon (High)",
                effort=effort,
                catalog_revision=CATALOG_REVISION,
            )
        if kind is TaskKind.CODE_REVIEW:
            if assurance_tier is AssuranceTier.HIGH_ASSURANCE:
                return ModelResolution(
                    role="legion_code_reviewer",
                    provider=Provider.GOOGLE,
                    model="google/gemini-4-carbon",
                    harness_alias="Gemini Carbon (High)",
                    effort="high",
                    catalog_revision=CATALOG_REVISION,
                )
            return ModelResolution(
                role="legion_code_reviewer",
                provider=Provider.GOOGLE,
                model="google/gemini-4-neon",
                harness_alias="Gemini Neon (Medium)",
                effort="medium",
                catalog_revision=CATALOG_REVISION,
            )
        if kind is TaskKind.TEST_DESIGN:
            return ModelResolution(
                role="legion_test_designer",
                provider=Provider.GOOGLE,
                model="google/gemini-4-helium",
                harness_alias="Gemini Helium (Medium)",
                effort="medium",
                catalog_revision=CATALOG_REVISION,
            )
        # IMPLEMENTATION
        if assurance_tier is AssuranceTier.LIGHTWEIGHT:
            return ModelResolution(
                role="legion_secondary_worker",
                provider=Provider.GOOGLE,
                model="google/gemini-4-hydrogen",
                harness_alias="Gemini Hydrogen (Medium)",
                effort="medium",
                catalog_revision=CATALOG_REVISION,
            )
        return ModelResolution(
            role="legion_inhouse_worker",
            provider=Provider.GOOGLE,
            model="google/gemini-4-helium",
            harness_alias="Gemini Helium (Medium)",
            effort="medium",
            catalog_revision=CATALOG_REVISION,
        )

    # Provider.OPENAI
    if kind in {TaskKind.ARCHITECTURE, TaskKind.ADVERSARIAL_REVIEW}:
        effort = "xhigh" if kind is TaskKind.ADVERSARIAL_REVIEW else "high"
        role = "legion_adversarial_reviewer" if kind is TaskKind.ADVERSARIAL_REVIEW else "legion_architect"
        return ModelResolution(
            role=role,
            provider=Provider.OPENAI,
            model="openai/gpt-6.3-astra",
            harness_alias="gpt-6.3-astra",
            effort=effort,
            catalog_revision=CATALOG_REVISION,
        )
    if kind is TaskKind.CODE_REVIEW:
        if assurance_tier is AssuranceTier.HIGH_ASSURANCE:
            return ModelResolution(
                role="legion_code_reviewer",
                provider=Provider.OPENAI,
                model="openai/gpt-6.3-astra",
                harness_alias="gpt-6.3-astra",
                effort="high",
                catalog_revision=CATALOG_REVISION,
            )
        return ModelResolution(
            role="legion_code_reviewer",
            provider=Provider.OPENAI,
            model="openai/gpt-6.2-sol",
            harness_alias="gpt-6.2-sol",
            effort="medium",
            catalog_revision=CATALOG_REVISION,
        )
    if kind is TaskKind.TEST_DESIGN:
        return ModelResolution(
            role="legion_test_designer",
            provider=Provider.OPENAI,
            model="openai/gpt-6.2-sol",
            harness_alias="gpt-6.2-sol",
            effort="medium",
            catalog_revision=CATALOG_REVISION,
        )
    if assurance_tier is AssuranceTier.LIGHTWEIGHT:
        return ModelResolution(
            role="legion_secondary_worker",
            provider=Provider.OPENAI,
            model="openai/gpt-6-luna",
            harness_alias="gpt-6-luna",
            effort="medium",
            catalog_revision=CATALOG_REVISION,
        )
    return ModelResolution(
        role="legion_inhouse_worker",
        provider=Provider.OPENAI,
        model="openai/gpt-6.2-sol",
        harness_alias="gpt-6.2-sol",
        effort="medium",
        catalog_revision=CATALOG_REVISION,
    )


BudgetMode = Literal["normal", "tight"]

SUPPORTED_ADAPTERS: tuple[str, ...] = ("codex", "agy", "prime", "claude")

DEFAULT_ADAPTER_BINARIES: dict[str, str] = {
    "codex": "codex",
    "agy": "agy",
    "prime": "prime-agent",
    "claude": "claude",
}


@dataclass(frozen=True)
class ApprovalsConfig:
    providers: tuple[str, ...] = ()
    models: tuple[str, ...] = ()
    deployments: tuple[str, ...] = ()
    explicit: bool = False


@dataclass(frozen=True)
class AdapterConfig:
    name: str
    enabled: bool = True
    enabled_modes: tuple[str, ...] = ("implement", "review")
    executable: str | None = None
    default_model: str | None = None
    entitled_models: tuple[str, ...] | None = None
    version_pins: dict[str, str] = field(default_factory=dict)
    max_concurrent_sessions: int = 2
    rate_limit_cooldown_sec: int = 90
    default_max_turns: int = 30
    configured: bool = False


@dataclass(frozen=True)
class ProfilePreferences:
    budget_mode: BudgetMode = "normal"
    preferred_adapters: tuple[str, ...] = ()


@dataclass(frozen=True)
class ProfileRestrictions:
    allowed_providers: tuple[str, ...] | None = None
    allowed_models: tuple[str, ...] | None = None
    excluded_adapters: tuple[str, ...] = ()


@dataclass(frozen=True)
class ProfileConcessions:
    allow_below_variant_floor: tuple[AssuranceTier, ...] = ()
    allow_same_family_review: tuple[AssuranceTier, ...] = ()
    allow_reserve_floor_bypass: tuple[AssuranceTier, ...] = ()
    defer_independent_review: tuple[AssuranceTier, ...] = ()


@dataclass(frozen=True)
class OperatingProfile:
    name: str
    description: str = ""
    preferences: ProfilePreferences = field(default_factory=ProfilePreferences)
    restrictions: ProfileRestrictions = field(default_factory=ProfileRestrictions)
    concessions: ProfileConcessions = field(default_factory=ProfileConcessions)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "preferences": {
                "budget_mode": self.preferences.budget_mode,
                "preferred_adapters": list(self.preferences.preferred_adapters),
            },
            "restrictions": {
                "allowed_providers": (
                    list(self.restrictions.allowed_providers)
                    if self.restrictions.allowed_providers is not None
                    else None
                ),
                "allowed_models": (
                    list(self.restrictions.allowed_models)
                    if self.restrictions.allowed_models is not None
                    else None
                ),
                "excluded_adapters": list(self.restrictions.excluded_adapters),
            },
            "concessions": {
                "allow_below_variant_floor": [t.value for t in self.concessions.allow_below_variant_floor],
                "allow_same_family_review": [t.value for t in self.concessions.allow_same_family_review],
                "allow_reserve_floor_bypass": [t.value for t in self.concessions.allow_reserve_floor_bypass],
                "defer_independent_review": [t.value for t in self.concessions.defer_independent_review],
            },
        }

    def fingerprint(self) -> str:
        canonical = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return "sha256:" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def _default_adapters() -> dict[str, AdapterConfig]:
    return {
        "codex": AdapterConfig(name="codex", enabled=True, enabled_modes=("implement", "review")),
        "agy": AdapterConfig(name="agy", enabled=True, enabled_modes=("implement", "review")),
        "prime": AdapterConfig(
            name="prime",
            enabled=True,
            enabled_modes=("implement",),
            max_concurrent_sessions=2,
            rate_limit_cooldown_sec=90,
            default_max_turns=30,
        ),
        "claude": AdapterConfig(name="claude", enabled=False, enabled_modes=("implement", "review")),
    }


def _default_profiles() -> dict[str, OperatingProfile]:
    return {
        "normal": OperatingProfile(
            name="normal",
            description="Standard routing and review requirements",
            preferences=ProfilePreferences(budget_mode="normal"),
        ),
    }


@dataclass(frozen=True)
class PathsConfig:
    scratch_dir: Path | None = None
    overrides: dict[Path, Path] = field(default_factory=dict)


@dataclass(frozen=True)
class LegionConfig:
    cache_ttl_sec: int = 60
    max_stale_sec: int = 900
    circuit_failure_threshold: int = 3
    circuit_cooldown_sec: int = 60
    accounting_lag_sec: int = 5
    agy_timeout_sec: float = 5.0
    codex_init_timeout_sec: float = 8.0
    codex_read_timeout_sec: float = 3.0
    agy_cmd: tuple[str, ...] = ("agy", "usage", "--json")
    codex_cmd: tuple[str, ...] = ("codex", "app-server")
    reserve_floor_bps: int = 1500
    google_5h_cliff_bps: int = 8800
    openai_max_tokens: int = 350_000
    drip_feed_bonus: float = 0.15
    drip_feed_min_pace: float = 0.95
    drip_feed_max_5h_bps: int = 7000
    concurrency_penalty: float = 0.10
    default_lease_ttl_sec: int = 1800
    affinity: dict[tuple[QuotaProvider, TaskKind], float] = field(
        default_factory=lambda: dict(_DEFAULT_AFFINITY)
    )
    exec_allowed_binaries: dict[Provider, tuple[str, ...]] = field(
        default_factory=lambda: dict(_DEFAULT_EXEC_ALLOWED_BINARIES)
    )
    exec_heartbeat_fraction: float = 0.33
    exec_kill_grace_sec: float = 5.0
    wt_base_dir: Path | None = None
    paths: PathsConfig = field(default_factory=PathsConfig)
    gemini_routing_mode: GeminiRoutingMode = "direct_first"
    default_profile: str = "normal"
    approvals: ApprovalsConfig = field(default_factory=ApprovalsConfig)
    adapters: dict[str, AdapterConfig] = field(default_factory=_default_adapters)
    deployments: dict[str, DeploymentSpec] = field(default_factory=dict)
    profiles: dict[str, OperatingProfile] = field(default_factory=_default_profiles)
    mandatory_prohibitions: tuple[str, ...] = ()

    def get_profile(self, name: str | None = None) -> OperatingProfile:
        target = name if name is not None else self.default_profile
        if target not in self.profiles:
            known = ", ".join(sorted(self.profiles))
            raise ConfigError(f"Unknown operating profile {target!r} (available: {known})")
        return self.profiles[target]

    def get_adapter(self, name: str) -> AdapterConfig:
        if name not in self.adapters:
            return AdapterConfig(name=name, enabled=False, enabled_modes=())
        return self.adapters[name]

    def allowed_binaries_for(self, provider: Provider) -> tuple[str, ...]:
        return self.exec_allowed_binaries.get(provider, ())

    def default_est_tokens(self, kind: TaskKind) -> int:
        return _DEFAULT_EST_TOKENS[kind]

    def default_est_wk_bps(self, kind: TaskKind) -> int:
        return _DEFAULT_EST_WK_BPS[kind]

    def default_est_5h_bps(self, kind: TaskKind) -> int:
        return _DEFAULT_EST_5H_BPS[kind]

    def affinity_bonus(self, provider: QuotaProvider, kind: TaskKind) -> float:
        return self.affinity.get((provider, kind), 0.0)

    def resolve_model(
        self,
        provider: Provider,
        kind: TaskKind,
        assurance_tier: AssuranceTier,
    ) -> ModelResolution:
        return _default_model_resolution(provider, kind, assurance_tier)


def resolve_state_dir(override: Path | None = None) -> Path:
    if override is not None:
        return override.expanduser()
    env_dir = os.environ.get("LEGION_STATE_DIR")
    if env_dir:
        return Path(env_dir).expanduser()
    xdg = os.environ.get("XDG_STATE_HOME")
    if xdg:
        return Path(xdg).expanduser() / "legion"
    return Path.home() / ".local" / "state" / "legion"


def default_config_path(override: Path | None = None) -> Path:
    if override is not None:
        return override.expanduser()
    env_cfg = os.environ.get("LEGION_CONFIG")
    if env_cfg:
        return Path(env_cfg).expanduser()
    xdg = os.environ.get("XDG_CONFIG_HOME")
    return (Path(xdg).expanduser() if xdg else Path.home() / ".config") / "legion" / "config.toml"


def resolve_shims_dir(config_override: Path | None = None) -> Path:
    return default_config_path(config_override).parent / "shims.d"


def resolve_config_path(override: Path | None = None) -> Path | None:
    if override is not None:
        return override.expanduser()
    env_cfg = os.environ.get("LEGION_CONFIG")
    if env_cfg:
        return Path(env_cfg).expanduser()
    default_path = default_config_path()
    return default_path if default_path.is_file() else None


def resolve_secrets_path(override: Path | None = None) -> Path | None:
    if override is not None:
        return override.expanduser()
    env_secrets = os.environ.get("LEGION_SECRETS_FILE")
    if env_secrets:
        return Path(env_secrets).expanduser()
    xdg = os.environ.get("XDG_CONFIG_HOME")
    default_path = (Path(xdg).expanduser() if xdg else Path.home() / ".config") / "legion" / "secrets.env"
    return default_path if default_path.is_file() else None


def _parse_secrets_env(raw: str) -> dict[str, str]:
    parsed: dict[str, str] = {}
    for line in raw.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("export "):
            stripped = stripped[7:].strip()
        if "=" not in stripped:
            continue
        key, value = stripped.split("=", 1)
        key = key.strip()
        value = value.strip()
        if not key:
            continue
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        if value:
            parsed[key] = value
    return parsed


def load_secret_env(names: tuple[str, ...], *, secrets_path: Path | None = None) -> str | None:
    """Resolve the first non-empty secret from process env, falling back to secrets.env."""
    for name in names:
        val = os.environ.get(name, "").strip()
        if val:
            return val
    resolved = resolve_secrets_path(secrets_path)
    if resolved is None or not resolved.is_file():
        return None
    try:
        raw = resolved.read_text(encoding="utf-8")
    except OSError:
        return None
    file_env = _parse_secrets_env(raw)
    for name in names:
        val = file_env.get(name, "").strip()
        if val:
            return val
    return None


def _get_positive_int(data: dict[str, Any], key: str, default: int, *, minimum: int = 0) -> int:
    raw = data.get(key, default)
    if not isinstance(raw, int) or isinstance(raw, bool) or raw < minimum:
        raise ConfigError(f"Config '{key}' must be an integer >= {minimum}")
    return raw


def _get_finite_float(
    data: dict[str, Any],
    key: str,
    default: float,
    *,
    strictly_positive: bool = True,
) -> float:
    raw = data.get(key, default)
    if not isinstance(raw, (int, float)) or isinstance(raw, bool):
        raise ConfigError(f"Config '{key}' must be a finite number")
    if isinstance(raw, float) and not math.isfinite(raw):
        raise ConfigError(f"Config '{key}' must be a finite number")
    if strictly_positive and raw <= 0:
        raise ConfigError(f"Config '{key}' must be a finite positive number")
    if not strictly_positive and raw < 0:
        raise ConfigError(f"Config '{key}' must be a finite non-negative number")
    val = float(raw)
    if not math.isfinite(val):
        raise ConfigError(f"Config '{key}' must be a finite number")
    return val


def _get_cmd(data: dict[str, Any], key: str, default: tuple[str, ...]) -> tuple[str, ...]:
    raw = data.get(key)
    if raw is None:
        return default
    if not isinstance(raw, list) or not raw or not all(isinstance(x, str) and x for x in raw):
        raise ConfigError(f"Config '{key}' must be a non-empty list of strings")
    return tuple(raw)


def _parse_affinity(raw_affinity: Any) -> dict[tuple[QuotaProvider, TaskKind], float]:
    affinity = dict(_DEFAULT_AFFINITY)
    if raw_affinity is None:
        return affinity
    if not isinstance(raw_affinity, dict):
        raise ConfigError("Config [routing.affinity] must be a table")
    for prov_key, kinds_tbl in raw_affinity.items():
        try:
            prov = QuotaProvider(prov_key)
        except ValueError as exc:
            raise ConfigError(f"Unknown affinity provider: {prov_key!r}") from exc
        if not isinstance(kinds_tbl, dict):
            raise ConfigError(f"Config [routing.affinity.{prov_key}] must be a table")
        for kind_key, bonus_raw in kinds_tbl.items():
            try:
                kind = TaskKind(kind_key)
            except ValueError as exc:
                raise ConfigError(f"Unknown affinity task kind: {kind_key!r}") from exc
            if (
                not isinstance(bonus_raw, (int, float))
                or isinstance(bonus_raw, bool)
                or not math.isfinite(float(bonus_raw))
            ):
                raise ConfigError(f"Affinity bonus for {prov_key}.{kind_key} must be finite")
            affinity[(prov, kind)] = float(bonus_raw)
    return affinity


def _parse_allowed_binaries(raw_bins: Any) -> dict[Provider, tuple[str, ...]]:
    allowed = dict(_DEFAULT_EXEC_ALLOWED_BINARIES)
    if raw_bins is None:
        return allowed
    if not isinstance(raw_bins, dict):
        raise ConfigError("Config [exec.allowed_binaries] must be a table")
    for prov_key, bins_raw in raw_bins.items():
        try:
            prov = Provider(prov_key)
        except ValueError as exc:
            raise ConfigError(f"Unknown exec allowed_binaries provider: {prov_key!r}") from exc
        if not isinstance(bins_raw, list) or not all(isinstance(x, str) and x.strip() for x in bins_raw):
            raise ConfigError(
                f"Config exec.allowed_binaries.{prov_key} must be a list of non-empty binary names"
            )
        allowed[prov] = tuple(x.strip() for x in bins_raw)
    return allowed


def _parse_str_list(raw: Any, ctx: str) -> tuple[str, ...]:
    if not isinstance(raw, list) or not all(isinstance(x, str) and x.strip() for x in raw):
        raise ConfigError(f"Config '{ctx}' must be a list of non-empty strings")
    return tuple(x.strip() for x in raw)


def _parse_tier_list(raw: Any, ctx: str) -> tuple[AssuranceTier, ...]:
    if raw is None:
        return ()
    if isinstance(raw, bool):
        raise ConfigError(
            f"Config '{ctx}' must be a list of assurance tiers (e.g. ['lightweight', 'standard']), not a boolean"
        )
    if not isinstance(raw, list) or not all(isinstance(x, str) for x in raw):
        raise ConfigError(f"Config '{ctx}' must be a list of assurance tiers")
    tiers: list[AssuranceTier] = []
    for item in raw:
        try:
            tiers.append(AssuranceTier(item))
        except ValueError as exc:
            raise ConfigError(f"Unknown assurance tier {item!r} in '{ctx}'") from exc
    return tuple(tiers)


def _parse_approvals(raw_sec: Any) -> ApprovalsConfig:
    if raw_sec is None:
        return ApprovalsConfig()
    if not isinstance(raw_sec, dict):
        raise ConfigError("Config [approvals] must be a table")
    providers = _parse_str_list(raw_sec.get("providers", []), "approvals.providers")
    raw_models = _parse_str_list(raw_sec.get("models", []), "approvals.models")
    canonical_models: list[str] = []
    for mid in raw_models:
        resolved = resolve_canonical_model(mid)
        canonical_models.append(resolved.model if resolved is not None else mid)
    deployments = _parse_str_list(raw_sec.get("deployments", []), "approvals.deployments")
    return ApprovalsConfig(
        providers=providers,
        models=tuple(dict.fromkeys(canonical_models)),
        deployments=deployments,
        explicit=True,
    )


def _parse_adapters(raw_sec: Any) -> dict[str, AdapterConfig]:
    adapters = _default_adapters()
    if raw_sec is None:
        return adapters
    if not isinstance(raw_sec, dict):
        raise ConfigError("Config [adapters] must be a table")
    for name, entry in raw_sec.items():
        if not isinstance(entry, dict):
            raise ConfigError(f"Config [adapters.{name}] must be a table")
        base = adapters.get(name, AdapterConfig(name=name, enabled=False))
        enabled = entry.get("enabled", base.enabled)
        if not isinstance(enabled, bool):
            raise ConfigError(f"Config adapters.{name}.enabled must be a boolean")
        modes_raw = entry.get("enabled_modes")
        modes = (
            _parse_str_list(modes_raw, f"adapters.{name}.enabled_modes")
            if modes_raw is not None
            else base.enabled_modes
        )
        for mode in modes:
            if mode not in {"implement", "review"}:
                raise ConfigError(f"Invalid mode {mode!r} in adapters.{name}.enabled_modes")
        exe_raw = entry.get("executable", base.executable)
        if exe_raw is not None and (not isinstance(exe_raw, str) or not exe_raw.strip()):
            raise ConfigError(f"Config adapters.{name}.executable must be a non-empty string")
        default_model = entry.get("default_model")
        if default_model is not None and (not isinstance(default_model, str) or not default_model.strip()):
            raise ConfigError(f"Config adapters.{name}.default_model must be a non-empty string")
        ent_raw = entry.get("entitled_models")
        entitled: tuple[str, ...] | None = None
        if ent_raw is not None:
            ent_list = _parse_str_list(ent_raw, f"adapters.{name}.entitled_models")
            norm_ent: list[str] = []
            for m in ent_list:
                res = resolve_canonical_model(m)
                norm_ent.append(res.model if res is not None else m)
            entitled = tuple(norm_ent)
        pins_raw = entry.get("version_pins", {})
        if not isinstance(pins_raw, dict) or not all(
            isinstance(k, str) and isinstance(v, str) for k, v in pins_raw.items()
        ):
            raise ConfigError(f"Config adapters.{name}.version_pins must be a string-to-string table")
        adapters[name] = AdapterConfig(
            name=name,
            enabled=enabled,
            enabled_modes=modes,
            default_model=default_model.strip() if default_model else None,
            executable=exe_raw.strip() if isinstance(exe_raw, str) else None,
            entitled_models=entitled,
            version_pins=dict(pins_raw),
            max_concurrent_sessions=_get_positive_int(
                entry, "max_concurrent_sessions", base.max_concurrent_sessions, minimum=1
            ),
            rate_limit_cooldown_sec=_get_positive_int(
                entry, "rate_limit_cooldown_sec", base.rate_limit_cooldown_sec, minimum=1
            ),
            default_max_turns=_get_positive_int(
                entry, "default_max_turns", base.default_max_turns, minimum=1
            ),
            configured=True,
        )
    return adapters


def _parse_deployments(raw_sec: Any) -> dict[str, DeploymentSpec]:
    if raw_sec is None:
        return {}
    if not isinstance(raw_sec, dict):
        raise ConfigError("Config [deployments] must be a table")
    deployments: dict[str, DeploymentSpec] = {}
    for dep_id, entry in raw_sec.items():
        if not isinstance(entry, dict):
            raise ConfigError(f"Config [deployments.{dep_id}] must be a table")
        raw_model = entry.get("model")
        provider = entry.get("provider")
        provider_model_id = entry.get("provider_model_id", raw_model)
        if not isinstance(raw_model, str) or not raw_model.strip():
            raise ConfigError(f"Config deployments.{dep_id}.model must be a non-empty string")
        if not isinstance(provider, str) or not provider.strip():
            raise ConfigError(f"Config deployments.{dep_id}.provider must be a non-empty string")
        if not isinstance(provider_model_id, str) or not provider_model_id.strip():
            raise ConfigError(f"Config deployments.{dep_id}.provider_model_id must be a non-empty string")
        resolved = resolve_canonical_model(raw_model)
        canonical_model = resolved.model if resolved is not None else raw_model.strip()
        dep_meta = entry.get("deployment", {})
        if not isinstance(dep_meta, dict):
            raise ConfigError(f"Config [deployments.{dep_id}.deployment] must be a table")
        pinned = entry.get("pinned", True)
        if not isinstance(pinned, bool):
            raise ConfigError(f"Config deployments.{dep_id}.pinned must be a boolean")
        deployments[dep_id] = DeploymentSpec(
            deployment_id=dep_id,
            model=canonical_model,
            provider=provider.strip(),
            provider_model_id=provider_model_id.strip(),
            gateway=entry.get("gateway") if isinstance(entry.get("gateway"), str) else None,
            pinned=pinned,
            egress_class=str(
                entry.get("egress_class", "local_only" if provider == "local" else "external_provider")
            ),
            host=dep_meta.get("host") if isinstance(dep_meta.get("host"), str) else None,
            runtime=dep_meta.get("runtime") if isinstance(dep_meta.get("runtime"), str) else None,
            quantization=dep_meta.get("quantization")
            if isinstance(dep_meta.get("quantization"), str)
            else None,
            revision=dep_meta.get("revision") if isinstance(dep_meta.get("revision"), str) else None,
        )
    return deployments


def _parse_profiles(raw_sec: Any) -> dict[str, OperatingProfile]:
    profiles = _default_profiles()
    if raw_sec is None:
        return profiles
    if not isinstance(raw_sec, dict):
        raise ConfigError("Config [profiles] must be a table")
    for name, entry in raw_sec.items():
        if not isinstance(entry, dict):
            raise ConfigError(f"Config [profiles.{name}] must be a table")
        desc = entry.get("description", "")
        if not isinstance(desc, str):
            raise ConfigError(f"Config profiles.{name}.description must be a string")
        pref_sec = entry.get("preferences", {})
        rest_sec = entry.get("restrictions", {})
        conc_sec = entry.get("concessions", {})
        if not isinstance(pref_sec, dict) or not isinstance(rest_sec, dict) or not isinstance(conc_sec, dict):
            raise ConfigError(
                f"Config profiles.{name} sections preferences, restrictions, and concessions must be tables"
            )
        budget_raw = pref_sec.get("budget_mode", entry.get("budget_mode", "normal"))
        if budget_raw not in {"normal", "tight"}:
            raise ConfigError(f"Config profiles.{name} budget_mode must be 'normal' or 'tight'")
        pref_adapters_raw = pref_sec.get("preferred_adapters", entry.get("preferred_adapters", []))
        prefs = ProfilePreferences(
            budget_mode=budget_raw,
            preferred_adapters=_parse_str_list(
                pref_adapters_raw, f"profiles.{name}.preferences.preferred_adapters"
            ),
        )
        allowed_prov_raw = rest_sec.get("allowed_providers", entry.get("allowed_providers"))
        allowed_mod_raw = rest_sec.get("allowed_models", entry.get("allowed_models"))
        excl_adapters_raw = rest_sec.get("excluded_adapters", entry.get("excluded_adapters", []))
        restrictions = ProfileRestrictions(
            allowed_providers=(
                _parse_str_list(allowed_prov_raw, f"profiles.{name}.restrictions.allowed_providers")
                if allowed_prov_raw is not None
                else None
            ),
            allowed_models=(
                _parse_str_list(allowed_mod_raw, f"profiles.{name}.restrictions.allowed_models")
                if allowed_mod_raw is not None
                else None
            ),
            excluded_adapters=_parse_str_list(
                excl_adapters_raw, f"profiles.{name}.restrictions.excluded_adapters"
            ),
        )
        concessions = ProfileConcessions(
            allow_below_variant_floor=_parse_tier_list(
                conc_sec.get("allow_below_variant_floor", entry.get("allow_below_variant_floor")),
                f"profiles.{name}.concessions.allow_below_variant_floor",
            ),
            allow_same_family_review=_parse_tier_list(
                conc_sec.get("allow_same_family_review", entry.get("allow_same_family_review")),
                f"profiles.{name}.concessions.allow_same_family_review",
            ),
            allow_reserve_floor_bypass=_parse_tier_list(
                conc_sec.get("allow_reserve_floor_bypass", entry.get("allow_reserve_floor_bypass")),
                f"profiles.{name}.concessions.allow_reserve_floor_bypass",
            ),
            defer_independent_review=_parse_tier_list(
                conc_sec.get("defer_independent_review", entry.get("defer_independent_review")),
                f"profiles.{name}.concessions.defer_independent_review",
            ),
        )
        profiles[name] = OperatingProfile(
            name=name,
            description=desc,
            preferences=prefs,
            restrictions=restrictions,
            concessions=concessions,
        )
    return profiles


def _parse_wt_base_dir(raw_sec: Any) -> Path | None:
    if raw_sec is None:
        return None
    if not isinstance(raw_sec, dict):
        raise ConfigError("Config [wt] must be a table")
    raw_dir = raw_sec.get("base_dir")
    if raw_dir is None:
        return None
    if not isinstance(raw_dir, str) or not raw_dir.strip():
        raise ConfigError("Config 'wt.base_dir' must be a non-empty path string")
    expanded = Path(raw_dir.strip()).expanduser()
    if not expanded.is_absolute():
        raise ConfigError("Config 'wt.base_dir' must be an absolute path (or start with '~')")
    return expanded


def _validate_abs_path_str(raw: Any, ctx: str) -> Path:
    if not isinstance(raw, str) or not raw.strip():
        raise ConfigError(f"Config '{ctx}' must be a non-empty path string")
    expanded = Path(raw.strip()).expanduser()
    if not expanded.is_absolute():
        raise ConfigError(f"Config '{ctx}' must be an absolute path (or start with '~')")
    return expanded.resolve(strict=False)


def _parse_paths(raw_sec: Any) -> PathsConfig:
    if raw_sec is None:
        return PathsConfig()
    if not isinstance(raw_sec, dict):
        raise ConfigError("Config [paths] must be a table")
    raw_scratch = raw_sec.get("scratch_dir")
    scratch_dir = (
        _validate_abs_path_str(raw_scratch, "paths.scratch_dir") if raw_scratch is not None else None
    )
    raw_overrides = raw_sec.get("overrides", {})
    if not isinstance(raw_overrides, dict):
        raise ConfigError("Config [paths.overrides] must be a table")
    overrides: dict[Path, Path] = {}
    for key, val in raw_overrides.items():
        prefix_path = _validate_abs_path_str(key, f"paths.overrides.{key}")
        target_path = _validate_abs_path_str(val, f"paths.overrides.{key}")
        overrides[prefix_path] = target_path
    return PathsConfig(scratch_dir=scratch_dir, overrides=overrides)


def _resolve_repo_identity(repo_path: Path | None = None) -> Path:
    """Resolve canonical main repo root (normalizing worktrees via git-common-dir) or cwd."""
    start = (repo_path if repo_path is not None else Path.cwd()).expanduser().resolve(strict=False)
    probe_dir = start if start.is_dir() else start.parent
    if probe_dir.is_dir():
        try:
            proc = subprocess.run(
                ["git", "-C", str(probe_dir), "rev-parse", "--path-format=absolute", "--git-common-dir"],
                capture_output=True,
                check=False,
            )
            if proc.returncode == 0:
                common_dir = Path(os.fsdecode(proc.stdout).strip()).resolve(strict=False)
                if common_dir.name == ".git":
                    return common_dir.parent
                return common_dir
        except OSError:
            pass
    return start


ScratchSource = Literal["cli", "env", "override", "config", "system_temp"]


def resolve_scratch_dir(
    config: LegionConfig | None = None,
    *,
    repo_path: Path | None = None,
    cli_override: Path | None = None,
) -> tuple[Path, ScratchSource]:
    """Resolve active scratch directory and its source using precedence:
    CLI flag > LEGION_SCRATCH_DIR > [paths.overrides] longest prefix > [paths].scratch_dir > system temp.
    """
    if cli_override is not None:
        return cli_override.expanduser().resolve(strict=False), "cli"
    env_val = os.environ.get("LEGION_SCRATCH_DIR", "").strip()
    if env_val:
        return Path(env_val).expanduser().resolve(strict=False), "env"
    cfg = config if config is not None else LegionConfig()
    if cfg.paths.overrides:
        repo_id = _resolve_repo_identity(repo_path)
        best_prefix: Path | None = None
        best_target: Path | None = None
        for prefix, target in cfg.paths.overrides.items():
            if repo_id.is_relative_to(prefix) and (
                best_prefix is None or len(prefix.parts) > len(best_prefix.parts)
            ):
                best_prefix = prefix
                best_target = target
        if best_target is not None:
            return best_target, "override"
    if cfg.paths.scratch_dir is not None:
        return cfg.paths.scratch_dir, "config"
    return Path(tempfile.gettempdir()).resolve(strict=False), "system_temp"


def ensure_scratch_layout(scratch_root: Path) -> Path:
    """Create scratch_root/{tmp,handoffs,reviews} and verify tmp is writable; return tmp dir."""
    tmp_dir = scratch_root / "tmp"
    for subdir in (tmp_dir, scratch_root / "handoffs", scratch_root / "reviews"):
        subdir.mkdir(parents=True, exist_ok=True)
    if not os.access(tmp_dir, os.W_OK):
        raise PermissionError(f"Scratch tmp directory is not writable: {tmp_dir}")
    return tmp_dir


def build_scratch_env(
    config: LegionConfig | None = None,
    *,
    repo_path: Path | None = None,
    cli_override: Path | None = None,
) -> dict[str, str]:
    """Build TMPDIR/LEGION_SCRATCH_DIR env overrides when a scratch dir is configured and writable.

    Returns an empty dict when falling back to system_temp or if the configured path is unwritable
    (e.g. inside a strict workspace sandbox).
    """
    scratch_root, source = resolve_scratch_dir(config, repo_path=repo_path, cli_override=cli_override)
    if source == "system_temp":
        return {}
    try:
        tmp_dir = ensure_scratch_layout(scratch_root)
    except OSError:
        return {}
    return {
        "LEGION_SCRATCH_DIR": str(scratch_root),
        "TMPDIR": str(tmp_dir),
        "TEMP": str(tmp_dir),
        "TMP": str(tmp_dir),
    }


def load_config(path: Path | None = None) -> LegionConfig:
    resolved = resolve_config_path(path)
    if resolved is None:
        return LegionConfig(
            gemini_routing_mode=validate_gemini_routing_mode(
                os.environ.get("GEMINI_API_ROUTING_MODE", "direct_first")
            )
        )
    if not resolved.is_file():
        raise ConfigError(f"Config file not found: {resolved}")
    try:
        raw = tomllib.loads(resolved.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise ConfigError(f"Failed to read config {resolved}: {exc}") from exc

    quota_sec = raw.get("quota", {})
    routing_sec = raw.get("routing", {})
    exec_sec = raw.get("exec", {})
    gemini_sec = raw.get("gemini", {})
    mandatory_sec = raw.get("mandatory", {})
    if not isinstance(gemini_sec, dict) or not isinstance(mandatory_sec, dict):
        raise ConfigError("Config [gemini] and [mandatory] must be tables")
    if not isinstance(quota_sec, dict) or not isinstance(routing_sec, dict) or not isinstance(exec_sec, dict):
        raise ConfigError("Config sections [quota], [routing], and [exec] must be tables")

    heartbeat_fraction = _get_finite_float(exec_sec, "heartbeat_fraction", 0.33)
    if heartbeat_fraction >= 1.0:
        raise ConfigError("Config 'heartbeat_fraction' must be in (0.0, 1.0)")

    profiles = _parse_profiles(raw.get("profiles"))
    default_profile = routing_sec.get("default_profile", "normal")
    if not isinstance(default_profile, str) or default_profile not in profiles:
        raise ConfigError(f"Config routing.default_profile {default_profile!r} not found in [profiles]")
    mandatory_prohibitions = _parse_str_list(mandatory_sec.get("prohibitions", []), "mandatory.prohibitions")

    return LegionConfig(
        cache_ttl_sec=_get_positive_int(quota_sec, "cache_ttl_sec", 60, minimum=0),
        max_stale_sec=_get_positive_int(quota_sec, "max_stale_sec", 900, minimum=0),
        circuit_failure_threshold=_get_positive_int(quota_sec, "circuit_failure_threshold", 3, minimum=1),
        circuit_cooldown_sec=_get_positive_int(quota_sec, "circuit_cooldown_sec", 60, minimum=1),
        accounting_lag_sec=_get_positive_int(quota_sec, "accounting_lag_sec", 5, minimum=0),
        agy_timeout_sec=_get_finite_float(quota_sec, "agy_timeout_sec", 5.0),
        codex_init_timeout_sec=_get_finite_float(quota_sec, "codex_init_timeout_sec", 8.0),
        codex_read_timeout_sec=_get_finite_float(quota_sec, "codex_read_timeout_sec", 3.0),
        agy_cmd=_get_cmd(quota_sec, "agy_cmd", ("agy", "usage", "--json")),
        codex_cmd=_get_cmd(quota_sec, "codex_cmd", ("codex", "app-server")),
        reserve_floor_bps=_get_positive_int(routing_sec, "reserve_floor_bps", 1500, minimum=0),
        google_5h_cliff_bps=_get_positive_int(routing_sec, "google_5h_cliff_bps", 8800, minimum=1),
        openai_max_tokens=_get_positive_int(routing_sec, "openai_max_tokens", 350_000, minimum=1),
        drip_feed_bonus=_get_finite_float(routing_sec, "drip_feed_bonus", 0.15, strictly_positive=False),
        drip_feed_min_pace=_get_finite_float(
            routing_sec, "drip_feed_min_pace", 0.95, strictly_positive=False
        ),
        drip_feed_max_5h_bps=_get_positive_int(routing_sec, "drip_feed_max_5h_bps", 7000, minimum=0),
        concurrency_penalty=_get_finite_float(
            routing_sec, "concurrency_penalty", 0.10, strictly_positive=False
        ),
        default_lease_ttl_sec=_get_positive_int(routing_sec, "default_lease_ttl_sec", 1800, minimum=1),
        affinity=_parse_affinity(routing_sec.get("affinity")),
        exec_allowed_binaries=_parse_allowed_binaries(exec_sec.get("allowed_binaries")),
        exec_heartbeat_fraction=heartbeat_fraction,
        exec_kill_grace_sec=_get_finite_float(exec_sec, "kill_grace_sec", 5.0),
        wt_base_dir=_parse_wt_base_dir(raw.get("wt")),
        paths=_parse_paths(raw.get("paths")),
        gemini_routing_mode=validate_gemini_routing_mode(
            os.environ.get("GEMINI_API_ROUTING_MODE", gemini_sec.get("routing_mode", "direct_first"))
        ),
        default_profile=default_profile,
        approvals=_parse_approvals(raw.get("approvals")),
        adapters=_parse_adapters(raw.get("adapters")),
        deployments=_parse_deployments(raw.get("deployments")),
        profiles=profiles,
        mandatory_prohibitions=mandatory_prohibitions,
    )
