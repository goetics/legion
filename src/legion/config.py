"""Configuration loader and XDG state directory resolution."""

from __future__ import annotations

import math
import os
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from legion.domain.errors import ConfigError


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


def _get_positive_int(data: dict[str, Any], key: str, default: int, *, minimum: int = 0) -> int:
    raw = data.get(key, default)
    if not isinstance(raw, int) or isinstance(raw, bool) or raw < minimum:
        raise ConfigError(f"Config '{key}' must be an integer >= {minimum}")
    return raw


def _get_positive_float(data: dict[str, Any], key: str, default: float) -> float:
    raw = data.get(key, default)
    if not isinstance(raw, (int, float)) or isinstance(raw, bool):
        raise ConfigError(f"Config '{key}' must be a finite positive number")
    if isinstance(raw, float) and not math.isfinite(raw):
        raise ConfigError(f"Config '{key}' must be a finite positive number")
    if raw <= 0:
        raise ConfigError(f"Config '{key}' must be a finite positive number")
    val = float(raw)
    if not math.isfinite(val):
        raise ConfigError(f"Config '{key}' must be a finite positive number")
    return val


def _get_cmd(data: dict[str, Any], key: str, default: tuple[str, ...]) -> tuple[str, ...]:
    raw = data.get(key)
    if raw is None:
        return default
    if not isinstance(raw, list) or not raw or not all(isinstance(x, str) and x for x in raw):
        raise ConfigError(f"Config '{key}' must be a non-empty list of strings")
    return tuple(raw)


def load_config(path: Path | None = None) -> LegionConfig:
    resolved = resolve_config_path(path)
    if resolved is None:
        return LegionConfig()
    if not resolved.is_file():
        raise ConfigError(f"Config file not found: {resolved}")
    try:
        raw = tomllib.loads(resolved.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise ConfigError(f"Failed to read config {resolved}: {exc}") from exc

    quota_sec = raw.get("quota", {})
    routing_sec = raw.get("routing", {})
    if not isinstance(quota_sec, dict) or not isinstance(routing_sec, dict):
        raise ConfigError("Config sections [quota] and [routing] must be tables")

    return LegionConfig(
        cache_ttl_sec=_get_positive_int(quota_sec, "cache_ttl_sec", 60, minimum=0),
        max_stale_sec=_get_positive_int(quota_sec, "max_stale_sec", 900, minimum=0),
        circuit_failure_threshold=_get_positive_int(quota_sec, "circuit_failure_threshold", 3, minimum=1),
        circuit_cooldown_sec=_get_positive_int(quota_sec, "circuit_cooldown_sec", 60, minimum=1),
        accounting_lag_sec=_get_positive_int(quota_sec, "accounting_lag_sec", 5, minimum=0),
        agy_timeout_sec=_get_positive_float(quota_sec, "agy_timeout_sec", 5.0),
        codex_init_timeout_sec=_get_positive_float(quota_sec, "codex_init_timeout_sec", 8.0),
        codex_read_timeout_sec=_get_positive_float(quota_sec, "codex_read_timeout_sec", 3.0),
        agy_cmd=_get_cmd(quota_sec, "agy_cmd", ("agy", "usage", "--json")),
        codex_cmd=_get_cmd(quota_sec, "codex_cmd", ("codex", "app-server")),
        reserve_floor_bps=_get_positive_int(routing_sec, "reserve_floor_bps", 1500, minimum=0),
        google_5h_cliff_bps=_get_positive_int(routing_sec, "google_5h_cliff_bps", 8800, minimum=1),
        openai_max_tokens=_get_positive_int(routing_sec, "openai_max_tokens", 350_000, minimum=1),
    )
