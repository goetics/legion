"""Configuration loader, validated model catalog, and XDG state directory resolution."""

from __future__ import annotations

import math
import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from legion.domain.errors import ConfigError
from legion.domain.models import AssuranceTier, ModelResolution, Privacy, Provider, QuotaProvider, TaskKind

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
    Provider.OPENROUTER: ("pi-runner",),
    Provider.GROQ: ("pi-runner",),
    Provider.OPENCODE: ("pi-runner",),
    Provider.OPENAI: ("codex",),
    Provider.GOOGLE: ("agy",),
    Provider.LOCAL: (),
}


def _default_model_resolution(
    provider: Provider,
    kind: TaskKind,
    assurance_tier: AssuranceTier,
) -> ModelResolution:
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
            effort = "xhigh" if kind is TaskKind.ADVERSARIAL_REVIEW else "high"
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
    gemini_routing_mode: GeminiRoutingMode = "direct_first"

    privacy_default: Privacy | None = None
    privacy_paths: dict[Path, Privacy] = field(default_factory=dict)
    pi_auth: Literal["legion", "pi"] = "legion"
    pi_private: dict[str, Any] = field(default_factory=dict)
    pi_groq: dict[str, Any] = field(default_factory=dict)
    pi_opencode: dict[str, Any] = field(default_factory=dict)
    pi_context: int = 65536
    pi_max_tokens: int = 8192

    def effective_privacy(self, task: Privacy, repo: Path | None = None) -> Privacy:
        levels = [task]
        if self.privacy_default:
            levels.append(self.privacy_default)
        if repo:
            levels.extend(
                level for path, level in self.privacy_paths.items() if repo.resolve().is_relative_to(path)
            )
        return max(levels, key=list(Privacy).index)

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


def resolve_config_path(override: Path | None = None) -> Path | None:
    if override is not None:
        return override.expanduser()
    env_cfg = os.environ.get("LEGION_CONFIG")
    if env_cfg:
        return Path(env_cfg).expanduser()
    xdg = os.environ.get("XDG_CONFIG_HOME")
    default_path = (Path(xdg).expanduser() if xdg else Path.home() / ".config") / "legion" / "config.toml"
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

    try:
        privacy = raw.get("privacy", {})
        default = Privacy(privacy["default"]) if "default" in privacy else None
        paths: dict[Path, Privacy] = {}
        for group in ("workspaces", "repositories"):
            for directory, level in privacy.get(group, {}).items():
                target = Path(directory).expanduser().resolve()
                paths[target] = max(
                    Privacy(level), paths.get(target, Privacy.PUBLIC), key=list(Privacy).index
                )
        pi = raw.get("pi", {})
        if (
            not isinstance(pi, dict)
            or not isinstance(privacy, dict)
            or set(privacy) - {"default", "workspaces", "repositories"}
        ):
            raise ConfigError("Invalid privacy configuration")
        if set(pi) - {"auth", "context", "max_tokens", "private", "groq", "opencode"} or any(
            not isinstance(pi.get(name, {}), dict) for name in ("private", "groq", "opencode")
        ):
            raise ConfigError("Invalid Pi configuration")
        if pi.get("auth", "legion") not in ("legion", "pi"):
            raise ConfigError("Pi auth must be legion or pi")
    except (AttributeError, TypeError, ValueError) as exc:
        raise ConfigError("Invalid privacy or Pi configuration") from exc

    quota_sec = raw.get("quota", {})
    routing_sec = raw.get("routing", {})
    exec_sec = raw.get("exec", {})
    gemini_sec = raw.get("gemini", {})
    if not isinstance(gemini_sec, dict):
        raise ConfigError("Config [gemini] must be a table")
    if not isinstance(quota_sec, dict) or not isinstance(routing_sec, dict) or not isinstance(exec_sec, dict):
        raise ConfigError("Config sections [quota], [routing], and [exec] must be tables")

    heartbeat_fraction = _get_finite_float(exec_sec, "heartbeat_fraction", 0.33)
    if heartbeat_fraction >= 1.0:
        raise ConfigError("Config 'heartbeat_fraction' must be in (0.0, 1.0)")

    return LegionConfig(
        privacy_default=default,
        privacy_paths=paths,
        pi_auth=pi.get("auth", "legion"),
        pi_private=pi.get("private", {}),
        pi_groq=pi.get("groq", {}),
        pi_opencode=pi.get("opencode", {}),
        pi_context=_get_positive_int(pi, "context", 65536, minimum=1024),
        pi_max_tokens=_get_positive_int(pi, "max_tokens", 8192, minimum=1),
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
        gemini_routing_mode=validate_gemini_routing_mode(
            os.environ.get("GEMINI_API_ROUTING_MODE", gemini_sec.get("routing_mode", "direct_first"))
        ),
    )
