"""Per-(runner, model, mode) capability registry and effort/prompt-guard resolution."""

from __future__ import annotations

import re
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from legion.domain.taxonomy import resolve_canonical_model
from legion.worker.adapters import WorkerMode, WorkerProvider


@dataclass(frozen=True)
class ModelCapabilities:
    supported_efforts: tuple[str, ...]
    default_max_turns: int | None = None
    supports_implement_shell: bool = True
    prompt_guards: tuple[str, ...] = ()


_DEFAULT_EFFORTS: tuple[str, ...] = ("low", "medium", "high", "xhigh")

# Explicit overrides where runner/model pairs differ from defaults.
_CAPABILITY_OVERRIDES: dict[tuple[WorkerProvider, str | None, WorkerMode | None], ModelCapabilities] = {
    # Headless agy denies Bash in implement mode.
    ("agy", None, "implement"): ModelCapabilities(
        supported_efforts=_DEFAULT_EFFORTS,
        supports_implement_shell=False,
    ),
    # Headless agy --mode plan aborts on .git/* protected path reads.
    ("agy", None, "review"): ModelCapabilities(
        supported_efforts=_DEFAULT_EFFORTS,
        supports_implement_shell=False,
        prompt_guards=(
            "Do not read or access .git/* paths (including .git/HEAD); inspect tracked source files only.",
        ),
    ),
    # gemini-4-carbon on agy supports low|medium|high (not xhigh).
    ("agy", "gemini-4-carbon", None): ModelCapabilities(
        supported_efforts=("low", "medium", "high"),
        supports_implement_shell=False,
    ),
    # gemini-4-helium on agy rejects --effort altogether.
    ("agy", "gemini-4-helium", None): ModelCapabilities(
        supported_efforts=(),
        supports_implement_shell=False,
    ),
}

_EFFORT_ORDER: tuple[str, ...] = ("low", "medium", "high", "xhigh")


@dataclass(frozen=True)
class ShimOverlay:
    shim_id: str
    provider: str
    model: str | None = None
    mode: str | None = None
    supported_efforts: tuple[str, ...] | None = None
    supports_implement_shell: bool | None = None
    prompt_guards: tuple[str, ...] = ()
    default_max_turns: int | None = None


_ALLOWED_SHIM_KEYS: frozenset[str] = frozenset(
    {
        "schema_version",
        "signature",
        "provider",
        "model",
        "mode",
        "supported_efforts",
        "supports_implement_shell",
        "prompt_guards",
        "default_max_turns",
    }
)


def load_active_shims(shims_dir: Path | None) -> tuple[ShimOverlay, ...]:
    """Load validated narrowing-only declarative TOML shims from ~/.config/legion/shims.d/*.toml."""
    if shims_dir is None or not shims_dir.is_dir():
        return ()
    overlays: list[ShimOverlay] = []
    for path in sorted(shims_dir.glob("*.toml")):
        if not re.fullmatch(r"[0-9a-f]{16}", path.stem) or path.is_symlink():
            continue
        try:
            raw: dict[str, Any] = tomllib.loads(path.read_text(encoding="utf-8"))
        except (OSError, tomllib.TOMLDecodeError):
            continue
        if raw.get("schema_version") != 1 or raw.get("signature") != path.stem:
            continue
        if not set(raw).issubset(_ALLOWED_SHIM_KEYS):
            continue
        provider = raw.get("provider")
        if not isinstance(provider, str) or not provider:
            continue
        eff_raw = raw.get("supported_efforts")
        efforts = (
            tuple(str(x) for x in eff_raw if isinstance(x, str) and x in _EFFORT_ORDER)
            if isinstance(eff_raw, list)
            else None
        )
        shell_raw = raw.get("supports_implement_shell")
        supports_shell = False if shell_raw is False else None
        guards_raw = raw.get("prompt_guards", [])
        guards = (
            tuple(str(x) for x in guards_raw if isinstance(x, str) and x.strip())
            if isinstance(guards_raw, list)
            else ()
        )
        turns_raw = raw.get("default_max_turns")
        max_turns = (
            turns_raw
            if isinstance(turns_raw, int) and not isinstance(turns_raw, bool) and turns_raw > 0
            else None
        )
        model = raw.get("model")
        identity = resolve_canonical_model(model) if isinstance(model, str) else None
        overlays.append(
            ShimOverlay(
                shim_id=str(raw.get("signature", path.stem)),
                provider=provider,
                model=identity.model if identity else model,
                mode=raw.get("mode") if isinstance(raw.get("mode"), str) else None,
                supported_efforts=efforts,
                supports_implement_shell=supports_shell,
                prompt_guards=guards,
                default_max_turns=max_turns,
            )
        )
    return tuple(overlays)


def get_capabilities(
    provider: WorkerProvider,
    model: str | None,
    mode: WorkerMode,
    *,
    shims: tuple[ShimOverlay, ...] = (),
) -> ModelCapabilities:
    identity = resolve_canonical_model(model)
    canonical = identity.model if identity is not None else model

    efforts = _DEFAULT_EFFORTS
    supports_shell = provider != "agy"
    guards: list[str] = []

    for key in (
        (provider, None, mode),
        (provider, canonical, None),
        (provider, canonical, mode),
    ):
        cap = _CAPABILITY_OVERRIDES.get(key)
        if cap is not None:
            efforts = cap.supported_efforts
            supports_shell = cap.supports_implement_shell
            guards.extend(cap.prompt_guards)

    turns = None
    for shim in shims:
        if shim.provider != provider:
            continue
        if shim.model is not None and shim.model != canonical:
            continue
        if shim.mode is not None and shim.mode != mode:
            continue
        if shim.supported_efforts is not None:
            efforts = tuple(e for e in efforts if e in shim.supported_efforts)
        if shim.supports_implement_shell is False:
            supports_shell = False
        guards.extend(shim.prompt_guards)
        turns = shim.default_max_turns or turns

    return ModelCapabilities(
        supported_efforts=efforts,
        default_max_turns=turns,
        supports_implement_shell=supports_shell,
        prompt_guards=tuple(dict.fromkeys(guards)),
    )


def resolve_effective_effort(
    provider: WorkerProvider,
    model: str | None,
    mode: WorkerMode,
    requested_effort: str | None,
    *,
    shims: tuple[ShimOverlay, ...] = (),
) -> tuple[str | None, str | None]:
    """Clamp or omit --effort based on (provider, model, mode) capabilities."""
    if requested_effort is None:
        return None, None
    caps = get_capabilities(provider, model, mode, shims=shims)
    if not caps.supported_efforts:
        return (
            None,
            f"Omitted unsupported --effort={requested_effort!r} for {provider}/{model or 'default'}",
        )
    if requested_effort in caps.supported_efforts:
        return requested_effort, None
    # Clamp downward to the highest supported effort below requested_effort.
    if requested_effort in _EFFORT_ORDER:
        req_idx = _EFFORT_ORDER.index(requested_effort)
        for idx in range(req_idx - 1, -1, -1):
            candidate = _EFFORT_ORDER[idx]
            if candidate in caps.supported_efforts:
                return (
                    candidate,
                    f"Clamped --effort={requested_effort!r} -> {candidate!r} for {provider}/{model or 'default'}",
                )
    fallback = caps.supported_efforts[-1]
    return (
        fallback,
        f"Adjusted --effort={requested_effort!r} -> {fallback!r} for {provider}/{model or 'default'}",
    )
