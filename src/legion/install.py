"""Adapter discovery, non-destructive zero-approval installation, and redacted doctor diagnostics."""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
import tomllib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import tomlkit

from legion.config import (
    DEFAULT_ADAPTER_BINARIES,
    SUPPORTED_ADAPTERS,
    LegionConfig,
    default_config_path,
    ensure_scratch_layout,
    load_config,
    resolve_scratch_dir,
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


def _write_validated_toml_atomically(target: Path, data: dict[str, Any]) -> None:
    """Serialize, round-trip validate with load_config, and atomically replace target."""
    rendered = tomlkit.dumps(data)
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
    scratch_dir: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_path": self.config_path,
            "existed_before": self.existed_before,
            "wrote_config": self.wrote_config,
            "adapters": [a.to_dict() for a in self.adapters],
            "approved_providers": list(self.approved_providers),
            "approved_models": list(self.approved_models),
            "scratch_dir": self.scratch_dir,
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


def _fresh_config_skeleton() -> tomlkit.TOMLDocument:
    doc = tomlkit.document()
    doc["routing"] = {"default_profile": "normal"}
    doc["approvals"] = {"providers": [], "models": [], "deployments": []}
    doc["adapters"] = {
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
    }
    doc["profiles"] = {
        "normal": {
            "description": "Standard routing and review requirements",
            "preferences": {"budget_mode": "normal"},
        },
        "economy": {
            "description": "Prefer inexpensive models and conserve paid quota",
            "preferences": {"budget_mode": "tight"},
            "concessions": {"allow_below_variant_floor": ["lightweight", "standard"]},
        },
    }
    doc.add(tomlkit.nl())
    doc.add(tomlkit.comment("[wt]"))
    doc.add(tomlkit.comment("Override where `legion wt` and `legion run` create worktrees."))
    doc.add(tomlkit.comment("Default: parallel to the repo dir (`<repo_parent>/.wt`) for same-mount CoW."))
    doc.add(tomlkit.comment('base_dir = "~/worktrees"'))
    doc.add(tomlkit.nl())
    doc.add(tomlkit.comment("[paths]"))
    doc.add(tomlkit.comment("Optional scratch directory for worker TMPDIR and ad-hoc handoffs/reviews."))
    doc.add(tomlkit.comment('Default: system temp (/tmp). Example: scratch_dir = "~/scratch"'))
    doc.add(tomlkit.comment('scratch_dir = "~/scratch"'))
    doc.add(tomlkit.comment("[paths.overrides]"))
    doc.add(tomlkit.comment('"~/code/work" = "/mnt/data/work-scratch"'))
    return doc


def _normalize_scratch_input(raw: str | Path | None) -> str | None:
    if raw is None:
        return None
    cleaned = str(raw).strip()
    if not cleaned:
        return None
    expanded = Path(cleaned).expanduser()
    if not expanded.is_absolute():
        raise ConfigError("scratch_dir must be an absolute path (or start with '~')")
    return cleaned


def run_install(
    *,
    config_path: Path | None = None,
    non_interactive: bool = False,
    approve_detected: bool = False,
    approve_providers: Sequence[str] = (),
    approve_models: Sequence[str] = (),
    scratch_dir: str | Path | None = None,
    dry_run: bool = False,
    interactive_confirm: bool | None = None,
) -> InstallResult:
    """Discover adapters and write/reconcile config.toml non-destructively with zero implicit fresh approvals."""
    target = default_config_path(config_path)
    existed = target.is_file()
    existing_cfg = load_config(target) if existed else None
    detected_states = discover_adapters(existing_cfg)
    notes: list[str] = []
    chosen_scratch = _normalize_scratch_input(scratch_dir)

    if existed and existing_cfg is not None:
        raw_doc: dict[str, Any] = tomlkit.parse(target.read_text(encoding="utf-8"))
        approvals_tbl = raw_doc.setdefault("approvals", {"providers": [], "models": [], "deployments": []})
        approved_providers = list(approvals_tbl.get("providers", []))
        approved_models = list(approvals_tbl.get("models", []))
        notes.extend(
            f"Newly detected adapter {st.name!r} left disabled; enable via `legion adapters enable {st.name}`"
            for st in detected_states
            if not existing_cfg.get_adapter(st.name).configured and st.detected
        )
        if not approve_providers and not approve_models and not approve_detected and chosen_scratch is None:
            return InstallResult(
                config_path=str(target),
                existed_before=True,
                wrote_config=False,
                adapters=detected_states,
                approved_providers=tuple(approved_providers),
                approved_models=tuple(approved_models),
                notes=tuple(notes),
                scratch_dir=(
                    str(existing_cfg.paths.scratch_dir)
                    if existing_cfg.paths.scratch_dir is not None
                    else None
                ),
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
        if chosen_scratch is not None:
            paths_tbl = raw_doc.setdefault("paths", {})
            paths_tbl["scratch_dir"] = chosen_scratch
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

            if chosen_scratch is None and interactive_confirm is None and sys.stdin.isatty():
                raw_scratch = input(
                    "Scratch directory for worker TMPDIR and handoffs (leave blank for system temp, e.g. ~/scratch): "
                ).strip()
                if raw_scratch:
                    chosen_scratch = _normalize_scratch_input(raw_scratch)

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
        if chosen_scratch is not None:
            raw_doc["paths"] = {"scratch_dir": chosen_scratch}

    wrote = False
    if not dry_run:
        _write_validated_toml_atomically(target, raw_doc)
        wrote = True
        if chosen_scratch is not None:
            try:
                ensure_scratch_layout(Path(chosen_scratch).expanduser().resolve(strict=False))
            except OSError as exc:
                notes.append(f"Configured scratch_dir {chosen_scratch!r} could not be created: {exc}")

    post_cfg = load_config(target) if wrote else existing_cfg
    final_states = discover_adapters(post_cfg)
    final_scratch = (
        str(post_cfg.paths.scratch_dir)
        if post_cfg is not None and post_cfg.paths.scratch_dir is not None
        else chosen_scratch
    )
    return InstallResult(
        config_path=str(target),
        existed_before=existed,
        wrote_config=wrote,
        adapters=final_states,
        approved_providers=tuple(approved_providers),
        approved_models=tuple(approved_models),
        notes=tuple(notes),
        scratch_dir=final_scratch,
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
        raw_doc: dict[str, Any] = tomlkit.parse(target.read_text(encoding="utf-8"))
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


_LOW_SCRATCH_FREE_BYTES = 4 * 1024 * 1024 * 1024


def _detect_fs_type(path: Path) -> str | None:
    """Return the mounted filesystem type for path on Linux via /proc/mounts, else None."""
    if not sys.platform.startswith("linux"):
        return None
    mounts_file = Path("/proc/mounts")
    if not mounts_file.is_file():
        return None
    probe = path.resolve(strict=False)
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    best_mount: Path | None = None
    best_fstype: str | None = None
    try:
        for line in mounts_file.read_text(encoding="utf-8", errors="replace").splitlines():
            parts = line.split()
            if len(parts) < 3:
                continue
            mount_point = Path(parts[1].replace("\\040", " "))
            fstype = parts[2]
            if probe.is_relative_to(mount_point) and (
                best_mount is None or len(mount_point.parts) > len(best_mount.parts)
            ):
                best_mount = mount_point
                best_fstype = fstype
    except OSError:
        return None
    return best_fstype


def _probe_scratch_dir(scratch_path: Path, source: str) -> dict[str, Any]:
    exists = scratch_path.is_dir()
    probe = scratch_path if exists else scratch_path.parent
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    writable = os.access(scratch_path, os.W_OK) if exists else os.access(probe, os.W_OK)
    free_bytes: int | None = None
    try:
        free_bytes = shutil.disk_usage(probe).free
    except OSError:
        free_bytes = None
    return {
        "path": str(scratch_path),
        "source": source,
        "exists": exists,
        "writable": writable,
        "fs_type": _detect_fs_type(scratch_path),
        "free_bytes": free_bytes,
    }


def run_doctor(*, config_path: Path | None = None, repo_path: Path | None = None) -> dict[str, Any]:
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

    scratch_path, scratch_source = resolve_scratch_dir(cfg, repo_path=repo_path)
    scratch_info = _probe_scratch_dir(scratch_path, scratch_source)
    if scratch_source != "system_temp" and not scratch_info["writable"]:
        warnings.append(
            f"Configured scratch_dir {scratch_path} is not writable; workers will fall back to system temp"
        )
    elif scratch_source == "system_temp":
        fs_type = scratch_info["fs_type"]
        free_bytes = scratch_info["free_bytes"]
        if fs_type == "tmpfs" or (free_bytes is not None and free_bytes < _LOW_SCRATCH_FREE_BYTES):
            free_gib = f"{free_bytes / (1024**3):.1f} GiB" if free_bytes is not None else "unknown"
            warnings.append(
                f"Scratch dir is using system temp ({scratch_path}, fs={fs_type or 'unknown'}, "
                f"free={free_gib}); run `legion install --scratch-dir ~/scratch` or set "
                f"[paths].scratch_dir to avoid /tmp exhaustion"
            )

    return {
        "ok": len(issues) == 0,
        "config_path": str(target),
        "config_exists": target.is_file(),
        "default_profile": cfg.default_profile if cfg is not None else "normal",
        "approved_provider_count": len(cfg.approvals.providers) if cfg is not None else 0,
        "approved_model_count": len(cfg.approvals.models) if cfg is not None else 0,
        "scratch": scratch_info,
        "adapters": [a.to_dict() for a in adapters],
        "issues": issues,
        "warnings": warnings,
    }
