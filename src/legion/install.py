"""Adapter discovery, non-destructive zero-approval installation, and redacted doctor diagnostics."""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import tomllib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from legion.config import (
    DEFAULT_ADAPTER_BINARIES,
    SUPPORTED_ADAPTERS,
    LegionConfig,
    default_config_path,
    load_config,
)
from legion.domain.errors import ConfigError
from legion.domain.taxonomy import DEFAULT_MODEL_REGISTRY, AdapterState

_ADAPTER_DEFAULT_MODES: dict[str, tuple[str, ...]] = {
    "codex": ("implement", "review"),
    "agy": ("review",),
    "prime": ("implement",),
    "claude": ("implement", "review"),
}

_ADAPTER_PROVIDER_MAP: dict[str, str] = {
    "codex": "openai",
    "agy": "google",
    "prime": "prime-intellect",
    "claude": "anthropic",
}


def _toml_key(key: str) -> str:
    if key and all(c.isalnum() or c in {"_", "-"} for c in key):
        return key
    return json.dumps(key)


def _toml_value(val: Any) -> str:
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, (int, float)):
        return str(val)
    if isinstance(val, str):
        return json.dumps(val)
    if isinstance(val, (list, tuple)):
        return "[" + ", ".join(_toml_value(x) for x in val) + "]"
    raise TypeError(f"Unsupported TOML scalar value: {type(val).__name__}")


def _dump_toml_table(table: dict[str, Any], prefix: tuple[str, ...] = ()) -> list[str]:
    lines: list[str] = []
    scalars = [(k, v) for k, v in table.items() if not isinstance(v, dict)]
    subtables = [(k, v) for k, v in table.items() if isinstance(v, dict)]

    if prefix and (scalars or not subtables):
        lines.append("[" + ".".join(_toml_key(p) for p in prefix) + "]")
    for k, v in scalars:
        lines.append(f"{_toml_key(k)} = {_toml_value(v)}")
    if prefix and scalars:
        lines.append("")
    for k, sub in subtables:
        lines.extend(_dump_toml_table(sub, (*prefix, k)))
    return lines


def _write_validated_toml_atomically(target: Path, data: dict[str, Any]) -> None:
    """Serialize, round-trip validate with load_config, and atomically replace target."""
    rendered = (
        "# Legion configuration (managed by `legion install`; safe to edit directly).\n\n"
        + "\n".join(_dump_toml_table(data)).rstrip()
        + "\n"
    )
    # Validate syntax & semantics before replacing the user's file.
    tomllib.loads(rendered)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".config-", suffix=".toml", dir=target.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(rendered)
        load_config(tmp_path)
        tmp_path.replace(target)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def discover_adapters(config: LegionConfig | None = None) -> tuple[AdapterState, ...]:
    """Discover supported adapters on PATH without running inference or auth probes."""
    cfg = config if config is not None else LegionConfig()
    states: list[AdapterState] = []
    for name in SUPPORTED_ADAPTERS:
        acfg = cfg.get_adapter(name)
        binary_target = acfg.executable or DEFAULT_ADAPTER_BINARIES[name]
        resolved = shutil.which(binary_target)
        detected = resolved is not None
        warnings: list[str] = []
        if acfg.configured and acfg.enabled and not detected:
            warnings.append(f"Configured adapter {name!r} executable not found on PATH")
        if name == "agy" and "implement" in acfg.enabled_modes:
            warnings.append("Headless agy denies Bash in implement mode; prefer enabled_modes = ['review']")
        if name == "claude" and acfg.enabled and sys.platform.startswith("linux"):
            if shutil.which("bwrap") is None or shutil.which("socat") is None:
                warnings.append("Claude implement sandbox on Linux requires 'bwrap' and 'socat' on PATH")
        states.append(
            AdapterState(
                name=name,
                supported=True,
                detected=detected,
                executable=resolved,
                configured=acfg.configured,
                enabled=acfg.enabled,
                enabled_modes=acfg.enabled_modes,
                authenticated=None,
                available=detected and acfg.enabled,
                warnings=tuple(warnings),
            )
        )
    return tuple(states)


@dataclass(frozen=True)
class InstallResult:
    config_path: str
    existed_before: bool
    wrote_config: bool
    adapters: tuple[AdapterState, ...]
    approved_providers: tuple[str, ...]
    approved_models: tuple[str, ...]
    notes: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_path": self.config_path,
            "existed_before": self.existed_before,
            "wrote_config": self.wrote_config,
            "adapters": [a.to_dict() for a in self.adapters],
            "approved_providers": list(self.approved_providers),
            "approved_models": list(self.approved_models),
            "notes": list(self.notes),
        }


def _active_models_for_providers(providers: set[str]) -> tuple[str, ...]:
    vendor_map = {
        "openai": "openai",
        "google": "google",
        "prime-intellect": "prime-intellect",
        "anthropic": "anthropic",
    }
    vendors = {vendor_map[p] for p in providers if p in vendor_map}
    return tuple(
        m.model for m in DEFAULT_MODEL_REGISTRY.values() if m.status.value == "active" and m.vendor in vendors
    )


def _fresh_config_skeleton() -> dict[str, Any]:
    return {
        "routing": {"default_profile": "normal"},
        "approvals": {"providers": [], "models": [], "deployments": []},
        "adapters": {
            "codex": {"enabled": False, "enabled_modes": ["implement", "review"]},
            "agy": {"enabled": False, "enabled_modes": ["review"]},
            "prime": {
                "enabled": False,
                "enabled_modes": ["implement"],
                "max_concurrent_sessions": 2,
                "rate_limit_cooldown_sec": 90,
                "default_max_turns": 30,
            },
            "claude": {"enabled": False, "enabled_modes": ["implement", "review"]},
        },
        "profiles": {
            "normal": {
                "description": "Standard routing and review requirements",
                "preferences": {"budget_mode": "normal"},
            },
            "economy": {
                "description": "Prefer inexpensive models and conserve paid quota",
                "preferences": {"budget_mode": "tight"},
                "concessions": {"allow_below_variant_floor": ["lightweight", "standard"]},
            },
        },
    }


def run_install(
    *,
    config_path: Path | None = None,
    non_interactive: bool = False,
    approve_detected: bool = False,
    approve_providers: Sequence[str] = (),
    approve_models: Sequence[str] = (),
    dry_run: bool = False,
    interactive_confirm: bool | None = None,
) -> InstallResult:
    """Discover adapters and write/reconcile config.toml non-destructively with zero implicit fresh approvals."""
    target = default_config_path(config_path)
    existed = target.is_file()
    existing_cfg = load_config(target) if existed else None
    detected_states = discover_adapters(existing_cfg)
    notes: list[str] = []

    if existed and existing_cfg is not None:
        raw_doc: dict[str, Any] = tomllib.loads(target.read_text(encoding="utf-8"))
        approvals_tbl = raw_doc.setdefault("approvals", {"providers": [], "models": [], "deployments": []})
        approved_providers = list(approvals_tbl.get("providers", []))
        approved_models = list(approvals_tbl.get("models", []))
        notes.extend(
            f"Newly detected adapter {st.name!r} left disabled; enable via `legion adapters enable {st.name}`"
            for st in detected_states
            if not existing_cfg.get_adapter(st.name).configured and st.detected
        )
        if not approve_providers and not approve_models and not approve_detected:
            return InstallResult(
                config_path=str(target),
                existed_before=True,
                wrote_config=False,
                adapters=detected_states,
                approved_providers=tuple(approved_providers),
                approved_models=tuple(approved_models),
                notes=tuple(notes),
            )
        if approve_detected:
            det_provs = {_ADAPTER_PROVIDER_MAP[st.name] for st in detected_states if st.detected}
            approved_providers = list(dict.fromkeys([*approved_providers, *sorted(det_provs)]))
            approved_models = list(
                dict.fromkeys([*approved_models, *_active_models_for_providers(det_provs)])
            )
        approved_providers = list(dict.fromkeys([*approved_providers, *approve_providers]))
        approved_models = list(dict.fromkeys([*approved_models, *approve_models]))
        approvals_tbl["providers"] = approved_providers
        approvals_tbl["models"] = approved_models
    else:
        raw_doc = _fresh_config_skeleton()
        proposed_providers = {_ADAPTER_PROVIDER_MAP[st.name] for st in detected_states if st.detected}
        approved_providers = []
        approved_models = []
        adapters_tbl = raw_doc["adapters"]

        if non_interactive:
            if approve_detected:
                approved_providers = sorted(proposed_providers)
                approved_models = list(_active_models_for_providers(proposed_providers))
                for st in detected_states:
                    if st.detected:
                        adapters_tbl[st.name]["enabled"] = True
        else:
            is_tty = sys.stdin.isatty() if interactive_confirm is None else interactive_confirm
            if is_tty and proposed_providers:
                answer = (
                    "y"
                    if interactive_confirm is True
                    else input(
                        f"Approve detected providers {sorted(proposed_providers)} and their active models? [y/N]: "
                    )
                    .strip()
                    .lower()
                )
                if answer in {"y", "yes"}:
                    approved_providers = sorted(proposed_providers)
                    approved_models = list(_active_models_for_providers(proposed_providers))
                    for st in detected_states:
                        if st.detected:
                            adapters_tbl[st.name]["enabled"] = True
                else:
                    notes.append("No approvals confirmed; edit [approvals] and [adapters.*] in config.toml")
            else:
                notes.append("Fresh install created zero approvals; edit [approvals] in config.toml")

        if approve_providers:
            approved_providers = list(dict.fromkeys([*approved_providers, *approve_providers]))
        if approve_models:
            approved_models = list(dict.fromkeys([*approved_models, *approve_models]))
        if not approved_providers and not approved_models and non_interactive:
            notes.append(
                "Fresh non-interactive install created zero approvals; pass --approve-detected or edit [approvals] in config.toml"
            )
        raw_doc["approvals"]["providers"] = approved_providers
        raw_doc["approvals"]["models"] = approved_models

    wrote = False
    if not dry_run:
        _write_validated_toml_atomically(target, raw_doc)
        wrote = True

    post_cfg = load_config(target) if wrote else existing_cfg
    final_states = discover_adapters(post_cfg)
    return InstallResult(
        config_path=str(target),
        existed_before=existed,
        wrote_config=wrote,
        adapters=final_states,
        approved_providers=tuple(approved_providers),
        approved_models=tuple(approved_models),
        notes=tuple(notes),
    )


def set_adapter_enabled(
    *,
    adapter_name: str,
    enabled: bool,
    modes: Sequence[str] | None = None,
    config_path: Path | None = None,
) -> Path:
    """Update only [adapters.<name>] in config.toml, preserving all other sections intact."""
    if adapter_name not in SUPPORTED_ADAPTERS:
        raise ValueError(f"Unsupported adapter {adapter_name!r}; expected one of {SUPPORTED_ADAPTERS}")
    target = default_config_path(config_path)
    if target.is_file():
        raw_doc: dict[str, Any] = tomllib.loads(target.read_text(encoding="utf-8"))
    else:
        raw_doc = _fresh_config_skeleton()
    adapters_tbl = raw_doc.setdefault("adapters", {})
    entry = adapters_tbl.setdefault(
        adapter_name, {"enabled": enabled, "enabled_modes": list(_ADAPTER_DEFAULT_MODES[adapter_name])}
    )
    entry["enabled"] = enabled
    if modes is not None:
        entry["enabled_modes"] = list(modes)
    _write_validated_toml_atomically(target, raw_doc)
    return target


def run_doctor(*, config_path: Path | None = None) -> dict[str, Any]:
    """Run actionable, credential-redacted diagnostics for Legion configuration and adapters."""
    target = default_config_path(config_path)
    issues: list[str] = []
    warnings: list[str] = []
    cfg: LegionConfig | None = None

    if target.is_file():
        try:
            raw = tomllib.loads(target.read_text(encoding="utf-8"))
            if any("key" in k.lower() or "token" in k.lower() or "secret" in k.lower() for k in raw):
                warnings.append(
                    "config.toml contains key/token-like top-level keys; keep secrets in secrets.env"
                )
            cfg = load_config(target)
        except (OSError, tomllib.TOMLDecodeError, ConfigError) as exc:
            issues.append(f"Invalid configuration in {target.name}: {type(exc).__name__}")
    else:
        warnings.append(f"Config file not found at {target}; run `legion install` to initialize")

    adapters = discover_adapters(cfg)
    for st in adapters:
        warnings.extend(st.warnings)
    if cfg is not None and not cfg.approvals.providers:
        warnings.append("No providers approved in [approvals]; routing will reject all dispatches")

    return {
        "ok": len(issues) == 0,
        "config_path": str(target),
        "config_exists": target.is_file(),
        "default_profile": cfg.default_profile if cfg is not None else "normal",
        "approved_provider_count": len(cfg.approvals.providers) if cfg is not None else 0,
        "approved_model_count": len(cfg.approvals.models) if cfg is not None else 0,
        "adapters": [a.to_dict() for a in adapters],
        "issues": issues,
        "warnings": warnings,
    }
