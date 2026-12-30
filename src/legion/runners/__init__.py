"""Native single-worker runner shims (`legion run`)."""

from legion.runners.executor import RunResult, run_shim
from legion.runners.shims import (
    CONTAINMENT_TRAILER,
    HARNESS_NAMES,
    HarnessInfo,
    HarnessSpec,
    build_shim_argv,
    discover_shims,
    get_harness_spec,
    resolve_harness,
)

__all__ = [
    "CONTAINMENT_TRAILER",
    "HARNESS_NAMES",
    "HarnessInfo",
    "HarnessSpec",
    "RunResult",
    "build_shim_argv",
    "discover_shims",
    "get_harness_spec",
    "resolve_harness",
    "run_shim",
]
