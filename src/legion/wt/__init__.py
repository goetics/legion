"""Cross-platform parallel Git worktree isolation engine (`legion wt`)."""

from legion.wt.engine import (
    CowProbeResult,
    WtCreateResult,
    WtEntry,
    WtListResult,
    WtTeardownResult,
    compute_wt_port,
    cow_copy,
    create_wt,
    diff_wt,
    list_wt,
    probe_cow,
    resolve_wt_base,
    teardown_wt,
)

__all__ = [
    "CowProbeResult",
    "WtCreateResult",
    "WtEntry",
    "WtListResult",
    "WtTeardownResult",
    "compute_wt_port",
    "cow_copy",
    "create_wt",
    "diff_wt",
    "list_wt",
    "probe_cow",
    "resolve_wt_base",
    "teardown_wt",
]
