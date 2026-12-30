"""Declarative CLI shim definitions and host binary discovery for `legion run`."""

from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass
from typing import Any, Literal

from legion.domain.errors import InvalidInputError

HarnessName = Literal["prime", "codex", "claude", "omp"]
HARNESS_NAMES: tuple[HarnessName, ...] = ("prime", "codex", "claude", "omp")

CONTAINMENT_TRAILER = (
    "Stay inside this worktree. Do not delegate, commit, push, reset, "
    "discard work, or weaken tests. Report files changed, verification and gaps."
)


@dataclass(frozen=True)
class HarnessSpec:
    name: HarnessName
    binary: str
    extra_env: tuple[tuple[str, str], ...]
    supports_native_gate: bool = False


@dataclass(frozen=True)
class HarnessInfo:
    harness: HarnessName
    binary: str
    path: str | None
    available: bool
    version: str | None
    supports_native_gate: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "harness": self.harness,
            "binary": self.binary,
            "path": self.path,
            "available": self.available,
            "version": self.version,
            "supports_native_gate": self.supports_native_gate,
        }


_REGISTRY: dict[HarnessName, HarnessSpec] = {
    "prime": HarnessSpec(
        name="prime",
        binary="prime-agent",
        extra_env=(("RLM_MAX_DEPTH", "0"), ("LEGION_WORKER_ACTIVE", "1")),
        supports_native_gate=True,
    ),
    "codex": HarnessSpec(
        name="codex",
        binary="codex",
        extra_env=(("GEMINI_CODEX_WORKER", "1"), ("LEGION_WORKER_ACTIVE", "1")),
    ),
    "claude": HarnessSpec(
        name="claude",
        binary="claude",
        extra_env=(("LEGION_WORKER_ACTIVE", "1"),),
    ),
    "omp": HarnessSpec(
        name="omp",
        binary="omp",
        extra_env=(("LEGION_WORKER_ACTIVE", "1"),),
    ),
}

_PROVIDER_TO_HARNESS: dict[str, HarnessName] = {
    "prime": "prime",
    "prime-intellect": "prime",
    "openai": "codex",
    "codex": "codex",
    "anthropic": "claude",
    "claude": "claude",
    "omp": "omp",
}


def get_harness_spec(name: str) -> HarnessSpec:
    key = name.strip().lower()
    if key not in _REGISTRY:
        supported = ", ".join(HARNESS_NAMES)
        raise InvalidInputError(f"Unsupported harness {name!r} (expected one of: {supported})")
    return _REGISTRY[key]


def resolve_harness(
    *,
    harness: str | None = None,
    provider: str | None = None,
    model: str | None = None,
) -> HarnessSpec:
    """Resolve a HarnessSpec from explicit --harness or route-derived provider/model."""
    if harness is not None:
        return get_harness_spec(harness)
    if provider is not None:
        prov_key = provider.strip().lower()
        mapped = _PROVIDER_TO_HARNESS.get(prov_key)
        if mapped is not None:
            return _REGISTRY[mapped]
    if model is not None:
        m = model.strip().lower()
        if "intellect" in m or m.startswith("prime/"):
            return _REGISTRY["prime"]
        if m.startswith(("openai/", "gpt-", "o1", "o3", "o4")):
            return _REGISTRY["codex"]
        if m.startswith(("anthropic/", "claude")):
            return _REGISTRY["claude"]
    raise InvalidInputError(
        "Unable to resolve harness; pass --harness <prime|codex|claude|omp> "
        "(or --lease-id / --provider / --model)"
    )


def build_shim_argv(
    spec: HarnessSpec,
    *,
    binary_path: str,
    prompt: str,
    model: str | None = None,
    effort: str | None = None,
    gate_cmd: str | None = None,
    max_turns: int = 15,
) -> tuple[str, ...]:
    """Construct verified CLI argv for the target harness."""
    if max_turns <= 0:
        raise InvalidInputError(f"max_turns must be > 0, got {max_turns}")

    if spec.name == "prime":
        argv = [
            binary_path,
            "--autonomous",
            "--autonomous-max-turns",
            str(max_turns),
        ]
        if model:
            argv.extend(["--model", model])
        if effort:
            argv.extend(["--thinking", effort])
        if gate_cmd:
            argv.extend(["--autonomous-gate", gate_cmd])
        argv.extend(["--", prompt])
        return tuple(argv)

    if spec.name == "codex":
        argv = [
            binary_path,
            "exec",
            "--ephemeral",
            "--sandbox",
            "workspace-write",
        ]
        if model:
            argv.extend(["--model", model.removeprefix("openai/")])
        argv.extend(["--", prompt])
        return tuple(argv)

    if spec.name == "claude":
        argv = [
            binary_path,
            "--print",
            "--no-session-persistence",
            "--permission-mode",
            "acceptEdits",
            "--permission-prompts",
            "none",
        ]
        if model:
            argv.extend(["--model", model.removeprefix("anthropic/")])
        if effort:
            argv.extend(["--effort", effort])
        argv.extend(["--", prompt])
        return tuple(argv)

    if spec.name == "omp":
        argv = [
            binary_path,
            "--print",
            "--no-session",
            "--no-pty",
        ]
        if model:
            argv.append(f"--model={model}")
        if effort:
            argv.append(f"--thinking={effort}")
        argv.extend(["--", prompt])
        return tuple(argv)

    raise InvalidInputError(f"Unsupported harness: {spec.name}")


def _probe_version(binary_path: str) -> str | None:
    try:
        proc = subprocess.run(
            [binary_path, "--version"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=5.0,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    raw = os.fsdecode(proc.stdout or proc.stderr).strip()
    if not raw:
        return None
    return raw.splitlines()[0].strip()


def discover_shims() -> tuple[HarnessInfo, ...]:
    """Inspect host PATH for supported runner binaries."""
    infos: list[HarnessInfo] = []
    for name in HARNESS_NAMES:
        spec = _REGISTRY[name]
        found = shutil.which(spec.binary)
        version = _probe_version(found) if found is not None else None
        infos.append(
            HarnessInfo(
                harness=spec.name,
                binary=spec.binary,
                path=found,
                available=found is not None,
                version=version,
                supports_native_gate=spec.supports_native_gate,
            )
        )
    return tuple(infos)
