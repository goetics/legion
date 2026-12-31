"""Thin argparse CLI adapter for Legion (zero business logic)."""

from __future__ import annotations

import argparse
import json
import sys
import uuid
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any, NoReturn

from legion.config import (
    build_scratch_env,
    default_config_path,
    load_config,
    resolve_scratch_dir,
    resolve_shims_dir,
    resolve_state_dir,
)
from legion.decisions.calibrate import (
    calibrate_traces,
    format_reliability_table,
    load_labeled_traces,
)
from legion.decisions.cli_helpers import execute_decide_command, load_questions_file
from legion.decisions.lockfile import lockfile_filename, lockfile_to_dict, write_lockfile
from legion.decisions.types import GEMINI_DECISION_2_SNAPSHOT_ID
from legion.domain.errors import (
    EXIT_EXEC_FAILED,
    EXIT_INVALID_INPUT,
    EXIT_NO_ELIGIBLE_PROVIDER,
    EXIT_OK,
    EXIT_POLICY_VIOLATION,
    EXIT_QUOTA_UNAVAILABLE,
    InvalidInputError,
    LegionError,
    WorktreePolicyError,
)
from legion.domain.models import (
    SCHEMA_VERSION,
    AssuranceTier,
    AttemptEvent,
    MeasurementStatus,
    Outcome,
    Provider,
    QuotaProvider,
    RouteDecision,
    RouteRequest,
    Sensitivity,
    SystemClock,
    TaskEvent,
    TaskKind,
    TaskStatus,
    bps_to_pct,
    format_utc,
)
from legion.install import discover_adapters, run_doctor, run_install, set_adapter_enabled
from legion.runners import HARNESS_NAMES, discover_shims, run_shim
from legion.service import ExecResult, LegionService, QuotaResult, RecordResult
from legion.shims import apply_proposed_shim, export_failure_report_markdown, summarize_failures
from legion.telemetry.reporter import ReportResult
from legion.worker import run_worker
from legion.worker.capabilities import load_active_shims
from legion.worker.evidence import ReviewEvidence
from legion.worktree import check_worktree, clean_worktree, create_worktree_job, extract_patch
from legion.wt import create_wt, diff_wt, list_wt, probe_cow, teardown_wt


class _LegionArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        raise InvalidInputError(message)


def _build_parser() -> argparse.ArgumentParser:
    root_common = _LegionArgumentParser(add_help=False)
    root_common.add_argument("--state-dir", type=Path, default=None, help="Override legion state directory")
    root_common.add_argument("--config", type=Path, default=None, help="Override config TOML path")
    root_common.add_argument(
        "--json", dest="as_json", action="store_true", default=False, help="Emit JSON stdout"
    )

    # Subparsers use SUPPRESS defaults so flags passed before the subcommand are preserved.
    sub_common = _LegionArgumentParser(add_help=False)
    sub_common.add_argument("--state-dir", type=Path, default=argparse.SUPPRESS, help=argparse.SUPPRESS)
    sub_common.add_argument("--config", type=Path, default=argparse.SUPPRESS, help=argparse.SUPPRESS)
    sub_common.add_argument(
        "--json", dest="as_json", action="store_true", default=argparse.SUPPRESS, help=argparse.SUPPRESS
    )

    parser = _LegionArgumentParser(
        prog="legion",
        description="Quota-aware router, in-flight lease tracker, and telemetry sidecar CLI.",
        parents=[root_common],
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_quota = sub.add_parser(
        "quota", parents=[sub_common], help="Poll or read cached provider quota snapshots"
    )
    p_quota.add_argument(
        "--provider",
        choices=["google", "openai", "all"],
        default="all",
        help="Provider to query (default: all)",
    )
    p_quota.add_argument(
        "--sensitivity",
        choices=[s.value for s in Sensitivity],
        default=Sensitivity.IN_HOUSE.value,
        help="Campaign sensitivity tier (local_only skips cloud polls)",
    )
    p_quota.add_argument(
        "--refresh", action="store_true", default=False, help="Bypass cache TTL and poll live"
    )

    p_record = sub.add_parser("record", parents=[sub_common], help="Append a task or attempt telemetry event")
    p_record.add_argument("--event", choices=["attempt", "task"], required=True, help="Telemetry event type")
    p_record.add_argument("--event-id", default=None, help="Idempotency UUID (auto-generated if omitted)")
    p_record.add_argument(
        "--dispatch-id",
        default=None,
        help="Dispatch ID from `legion route` (auto-fills attempt metadata and duration)",
    )
    p_record.add_argument("--campaign-id", default=None, help="Campaign identifier")
    p_record.add_argument("--task-id", default=None, help="Task identifier")
    p_record.add_argument("--kind", choices=[k.value for k in TaskKind], default=None, help="Task kind")
    p_record.add_argument("--slice", dest="slice_name", default=None, help="Optional slice identifier")
    p_record.add_argument("--notes", default=None, help="Optional notes (UTF-8 byte-bounded)")

    # Attempt-specific options
    p_record.add_argument(
        "--attempt-id", default=None, help="Attempt identifier (required for --event attempt)"
    )
    p_record.add_argument(
        "--provider",
        choices=[p.value for p in Provider],
        default=None,
        help="Provider (required for --event attempt)",
    )
    p_record.add_argument("--model", default=None, help="Model slug (required for --event attempt)")
    p_record.add_argument(
        "--outcome",
        choices=[o.value for o in Outcome],
        default=None,
        help="Attempt outcome (required for --event attempt)",
    )
    p_record.add_argument("--lease-id", default=None, help="Associated in-flight lease ID")
    p_record.add_argument("--role", default=None, help="Logical Legion role")
    p_record.add_argument("--effort", default=None, help="Reasoning effort tier")
    p_record.add_argument(
        "--measurement-status",
        choices=[m.value for m in MeasurementStatus],
        default=None,
        help="Token/cost measurement status",
    )
    p_record.add_argument("--input-tokens", type=int, default=None)
    p_record.add_argument("--cached-input-tokens", type=int, default=None)
    p_record.add_argument("--output-tokens", type=int, default=None)
    p_record.add_argument("--reasoning-tokens", type=int, default=None)
    p_record.add_argument("--total-tokens", type=int, default=None)
    p_record.add_argument("--duration-sec", type=float, default=None)
    p_record.add_argument("--cost-usd", type=float, default=None)

    # Task-specific options
    p_record.add_argument(
        "--status",
        choices=[s.value for s in TaskStatus],
        default=None,
        help="Task terminal status (required for --event task)",
    )
    p_record.add_argument(
        "--final-provider",
        choices=[p.value for p in Provider],
        default=None,
        help="Final accepted provider (nullable for BLOCKED/FAILED)",
    )
    p_record.add_argument("--final-model", default=None, help="Final accepted model (nullable)")

    p_route = sub.add_parser("route", parents=[sub_common], help="Select optimal provider and acquire lease")
    p_route.add_argument("--no-shell-required", action="store_true")
    p_route.add_argument("--campaign-id", required=True, help="Campaign identifier")
    p_route.add_argument("--task-id", required=True, help="Task identifier")
    p_route.add_argument("--attempt-id", required=True, help="Attempt identifier (idempotency key)")
    p_route.add_argument("--kind", choices=[k.value for k in TaskKind], required=True, help="Task kind")
    p_route.add_argument(
        "--sensitivity",
        choices=[s.value for s in Sensitivity],
        required=True,
        help="Campaign sensitivity tier",
    )
    p_route.add_argument(
        "--assurance-tier",
        choices=[t.value for t in AssuranceTier],
        default=AssuranceTier.STANDARD.value,
        help="Assurance tier (default: standard)",
    )
    p_route.add_argument(
        "--author-provider",
        choices=[p.value for p in Provider] + ["none"],
        default="none",
        help="Author provider (required for ADVERSARIAL_REVIEW and high-assurance CODE_REVIEW)",
    )
    p_route.add_argument("--est-tokens", type=int, default=None, help="Estimated total context tokens")
    p_route.add_argument("--est-5h-bps", type=int, default=None, help="Estimated 5h quota cost in bps")
    p_route.add_argument("--est-wk-bps", type=int, default=None, help="Estimated weekly quota cost in bps")
    p_route.add_argument(
        "--exclude-prime",
        action="store_true",
        default=False,
        help="Exclude PRIME even on nonsensitive implementation (e.g. after PRIME strike/outage)",
    )
    p_route.add_argument("--lease-ttl", type=int, default=None, help="Lease TTL in seconds (default: 1800)")
    p_route.add_argument("--refresh", action="store_true", default=False, help="Force live quota refresh")
    p_route.add_argument(
        "--dry-run", action="store_true", default=False, help="Evaluate without acquiring a lease"
    )
    p_route.add_argument("--profile", default=None, help="Named operating profile from config.toml")
    p_route.add_argument(
        "--explain",
        action="store_true",
        default=False,
        help="Explain live selection, including quota, without acquiring a lease or dispatch",
    )
    p_route.add_argument(
        "--author-model", default=None, help="Author canonical model ID for review provenance"
    )
    p_route.add_argument(
        "--author-dispatch-id", default=None, help="Verified author dispatch ID for review provenance"
    )
    p_route.add_argument(
        "--egress-scope",
        action="append",
        default=[],
        help="Reviewed file/directory path(s) covered by a verified exceptional egress authorization",
    )

    p_sens = sub.add_parser(
        "sensitivity", parents=[sub_common], help="Inspect or reclassify campaign sensitivity"
    )
    sens_sub = p_sens.add_subparsers(dest="sensitivity_action", required=True)
    p_sens_show = sens_sub.add_parser(
        "show", parents=[sub_common], help="Show authoritative stored campaign sensitivity"
    )
    p_sens_show.add_argument("--campaign-id", required=True, help="Campaign identifier")
    p_sens_reclass = sens_sub.add_parser(
        "reclassify",
        parents=[sub_common],
        help="Reclassify campaign sensitivity (downgrades require interactive TTY confirmation and --scope)",
    )
    p_sens_reclass.add_argument("--campaign-id", required=True, help="Campaign identifier")
    p_sens_reclass.add_argument(
        "--to",
        dest="target_sensitivity",
        choices=[s.value for s in Sensitivity],
        required=True,
        help="Target sensitivity tier",
    )
    p_sens_reclass.add_argument("--reason", required=True, help="Reason for reclassification")
    p_sens_reclass.add_argument(
        "--scope",
        type=Path,
        action="append",
        default=[],
        help="Reviewed file/directory path(s) (required for sensitivity downgrades)",
    )

    p_egress = sub.add_parser(
        "egress", parents=[sub_common], help="Authorize or revoke scope-bound exceptional egress"
    )
    egress_sub = p_egress.add_subparsers(dest="egress_action", required=True)
    p_eg_auth = egress_sub.add_parser(
        "authorize",
        parents=[sub_common],
        help="Authorize time- and scope-bound exceptional egress (requires interactive TTY confirmation)",
    )
    p_eg_auth.add_argument("--task-id", required=True, help="Task identifier")
    p_eg_auth.add_argument(
        "--deployment",
        required=True,
        help="Destination adapter or deployment ID (e.g. prime, codex, agy)",
    )
    p_eg_auth.add_argument("--provider", required=True, help="Destination provider name")
    p_eg_auth.add_argument(
        "--sensitivity",
        choices=[s.value for s in Sensitivity],
        required=True,
        help="Original campaign sensitivity tier",
    )
    p_eg_auth.add_argument(
        "--scope",
        type=Path,
        action="append",
        required=True,
        help="Reviewed file/directory path(s) covered by this authorization",
    )
    p_eg_auth.add_argument("--reason", required=True, help="Reason for exceptional egress")
    p_eg_auth.add_argument(
        "--ttl-sec", type=int, default=1800, help="Authorization TTL in seconds (default: 1800)"
    )
    p_eg_rev = egress_sub.add_parser(
        "revoke", parents=[sub_common], help="Revoke an active exceptional egress authorization"
    )
    p_eg_rev.add_argument("--auth-id", required=True, help="Egress authorization ID to revoke")
    p_eg_rev.add_argument("--reason", required=True, help="Reason for revocation")

    p_install = sub.add_parser(
        "install", parents=[sub_common], help="Discover adapters and initialize/reconcile config.toml"
    )
    p_install.add_argument("--non-interactive", action="store_true", default=False)
    p_install.add_argument("--approve-detected", action="store_true", default=False)
    p_install.add_argument("--approve-provider", action="append", default=[])
    p_install.add_argument("--approve-model", action="append", default=[])
    p_install.add_argument(
        "--scratch-dir",
        default=None,
        help="Configure [paths].scratch_dir for worker TMPDIR and handoffs (e.g. ~/scratch)",
    )
    p_install.add_argument("--dry-run", action="store_true", default=False)

    p_adapters = sub.add_parser("adapters", parents=[sub_common], help="Inspect or toggle supported adapters")
    adapters_sub = p_adapters.add_subparsers(dest="adapters_action", required=True)
    adapters_sub.add_parser("list", parents=[sub_common], help="List supported adapters and detection state")
    p_ad_en = adapters_sub.add_parser("enable", parents=[sub_common], help="Enable an adapter")
    p_ad_en.add_argument("name")
    p_ad_en.add_argument("--modes", default=None, help="Comma-separated modes (implement,review)")
    p_ad_dis = adapters_sub.add_parser("disable", parents=[sub_common], help="Disable an adapter")
    p_ad_dis.add_argument("name")

    p_profiles = sub.add_parser("profiles", parents=[sub_common], help="Inspect named operating profiles")
    profiles_sub = p_profiles.add_subparsers(dest="profiles_action", required=True)
    profiles_sub.add_parser("list", parents=[sub_common], help="List configured profiles")
    p_prof_show = profiles_sub.add_parser("show", parents=[sub_common], help="Show profile details")
    p_prof_show.add_argument("name")

    sub.add_parser("doctor", parents=[sub_common], help="Run redacted configuration and adapter diagnostics")
    p_cfg = sub.add_parser("config", parents=[sub_common], help="Inspect Legion configuration paths")
    cfg_sub = p_cfg.add_subparsers(dest="config_action", required=True)
    cfg_sub.add_parser("path", parents=[sub_common], help="Print active config.toml path")
    p_cfg_scratch = cfg_sub.add_parser(
        "scratch", parents=[sub_common], help="Print resolved scratch directory"
    )
    p_cfg_scratch.add_argument(
        "--repo",
        type=Path,
        default=None,
        help="Repository or directory path for [paths.overrides] matching (default: cwd)",
    )
    p_cfg_scratch.add_argument(
        "--scratch-dir",
        type=Path,
        default=None,
        help="Explicit scratch directory override",
    )

    sub.add_parser("sessions", parents=[sub_common], help="Show active leases, dispatches, and cooldowns")

    p_fail = sub.add_parser(
        "failures", parents=[sub_common], help="Inspect classified worker failure telemetry"
    )
    p_fail.add_argument("--min-count", type=int, default=1)
    p_fail.add_argument(
        "--export-sig", default=None, help="Export redacted Markdown issue brief for signature"
    )

    p_shim = sub.add_parser("shim", parents=[sub_common], help="Inspect or apply propose-only 3x shims")
    shim_sub = p_shim.add_subparsers(dest="shim_action", required=True)
    shim_sub.add_parser("list", parents=[sub_common], help="List actionable propose-only shim proposals")
    p_shim_apply = shim_sub.add_parser(
        "apply", parents=[sub_common], help="Apply a proposed shim by signature"
    )
    p_shim_apply.add_argument("signature")

    p_lease = sub.add_parser("lease", parents=[sub_common], help="Renew or cancel active in-flight leases")
    lease_sub = p_lease.add_subparsers(dest="lease_action", required=True)
    p_renew = lease_sub.add_parser("renew", parents=[sub_common], help="Extend an active lease TTL")
    p_renew.add_argument("--lease-id", required=True, help="Lease ID to renew")
    p_renew.add_argument("--extend-sec", type=int, default=1800, help="Seconds to extend TTL")

    p_cancel = lease_sub.add_parser("cancel", parents=[sub_common], help="Cancel an active/pending lease")
    p_cancel.add_argument("--lease-id", required=True, help="Lease ID to cancel")
    p_cancel.add_argument("--reason", required=True, help="Cancellation reason")

    p_report = sub.add_parser(
        "report", parents=[sub_common], help="Query JSONL telemetry via DuckDB analytics"
    )
    p_report.add_argument("--since", default=None, help="Window start (RFC3339 or relative e.g. 7d, 14d)")
    p_report.add_argument("--until", default=None, help="Window end (RFC3339 or relative)")
    p_report.add_argument(
        "--provider",
        choices=[p.value for p in Provider] + ["all"],
        default="all",
        help="Filter by provider (default: all)",
    )
    p_report.add_argument("--campaign-id", default=None, help="Filter by campaign ID")

    p_exec = sub.add_parser(
        "exec",
        parents=[sub_common],
        help="Execute a routed worker CLI command with lease heartbeat and telemetry",
    )
    p_exec.add_argument("--dispatch-id", default=None, help="Dispatch ID returned by `legion route`")
    p_exec.add_argument(
        "--lease-id",
        default=None,
        help="Lease ID returned by `legion route` (alias for --dispatch-id on metered providers)",
    )
    p_exec.add_argument("--cwd", type=Path, default=None, help="Working directory for the worker process")
    p_exec.add_argument(
        "--timeout-sec",
        type=float,
        default=None,
        help="Optional hard timeout in seconds before reaping the worker process group",
    )
    p_exec.add_argument(
        "--on-zero",
        choices=["defer", "accept"],
        default="defer",
        help="On exit 0: 'defer' (default, wait for review/record) or 'accept' (record ACCEPTED immediately)",
    )
    p_exec.add_argument(
        "--log-file",
        type=Path,
        default=None,
        help="Redirect worker stdout/stderr to a log file instead of inheriting stdio",
    )

    p_decide = sub.add_parser(
        "decide",
        parents=[sub_common],
        help="Run a calibrated System One decision batch via Gemini Decision 2 (direct_first: Google direct with OpenRouter failover)",
    )
    p_decide.add_argument("--route-id", required=True, help="Route identifier")
    p_decide.add_argument(
        "--questions", type=Path, required=True, help="Path to JSON file defining nouls/choices/scores"
    )
    state_grp = p_decide.add_mutually_exclusive_group(required=True)
    state_grp.add_argument("--state", type=Path, default=None, help="Path to JSON or text state file")
    state_grp.add_argument("--state-json", default=None, help="Inline JSON object or string state")
    cal_grp = p_decide.add_mutually_exclusive_group(required=True)
    cal_grp.add_argument(
        "--lockfile", type=Path, default=None, help="Path to verified calibration lockfile JSON"
    )
    cal_grp.add_argument(
        "--raw",
        action="store_true",
        default=False,
        help="Uncalibrated trace-collection mode (omits confidence gates; marks calibrated=false)",
    )
    p_decide.add_argument(
        "--sensitivity",
        choices=[s.value for s in Sensitivity],
        default=Sensitivity.IN_HOUSE.value,
        help="Campaign sensitivity tier (local_only hard-rejects cloud calls)",
    )
    p_decide.add_argument("--timeout-sec", type=float, default=10.0, help="HTTP timeout in seconds")

    p_cal = sub.add_parser(
        "calibrate",
        parents=[sub_common],
        help="Compute 10-bin ECE, Brier score, and write a verified calibration lockfile",
    )
    p_cal.add_argument("--traces", type=Path, required=True, help="Path to JSONL labeled traces (N >= 100)")
    p_cal.add_argument("--route-id", required=True, help="Route identifier")
    hash_grp = p_cal.add_mutually_exclusive_group(required=True)
    hash_grp.add_argument(
        "--question-prompt-hash", default=None, help="SHA-256 hash of canonicalized question criteria"
    )
    hash_grp.add_argument(
        "--questions",
        type=Path,
        default=None,
        help="Path to JSON question spec file (computes canonical question_prompt_hash automatically)",
    )
    p_cal.add_argument(
        "--model-version-id",
        default=GEMINI_DECISION_2_SNAPSHOT_ID,
        help=f"Pinned model snapshot ID (default: {GEMINI_DECISION_2_SNAPSHOT_ID})",
    )
    p_cal.add_argument("--out-dir", type=Path, default=Path(), help="Directory to write lockfile JSON")
    p_cal.add_argument(
        "--max-escalation-rate",
        type=float,
        default=0.20,
        help="Maximum allowed escalation rate for operating-point selection (default: 0.20)",
    )
    p_cal.add_argument("--choice-tau-confidence", type=float, default=None, help="Optional choice cutoff")
    p_cal.add_argument("--score-tau-confidence", type=float, default=None, help="Optional score cutoff")

    worker = sub.add_parser("worker", parents=[sub_common], help="Run a provider worker")
    worker_actions = worker.add_subparsers(dest="worker_action", required=True)
    run = worker_actions.add_parser("run", parents=[sub_common])
    run.add_argument("--provider", choices=["prime", "codex", "agy", "claude"], required=True)
    run.add_argument("--mode", choices=["implement", "review"], required=True)
    run.add_argument("--repo", type=Path, required=True)
    run.add_argument("--dispatch-id", default=None, help="Dispatch ID returned by `legion route`")
    run.add_argument(
        "--lease-id",
        default=None,
        help="Lease ID returned by `legion route` (alias for --dispatch-id on metered providers)",
    )
    run.add_argument(
        "--on-zero",
        choices=["defer", "accept"],
        default="defer",
        help="With --dispatch-id/--lease-id on exit 0: 'defer' (default) or 'accept'",
    )
    run.add_argument("--owned", action="append", default=[])
    run.add_argument("--locked-test", action="append", default=[])
    run.add_argument("--model")
    run.add_argument("--author-model")
    run.add_argument("--no-shell-required", action="store_true")
    run.add_argument("--effort")
    run.add_argument("--gate")
    run.add_argument("--max-turns", type=int)
    run.add_argument("--timeout-sec", type=float)
    run.add_argument("--task-file", type=Path)
    run.add_argument(
        "--attach-screenshot",
        action="append",
        default=[],
        metavar="PATH",
        help="Review only: repo-relative PNG (up to four, 10 MiB each)",
    )
    run.add_argument(
        "--attach-gate-json",
        action="append",
        default=[],
        metavar="PATH",
        help="Review only: repo-relative Gate G1 JSON (one, 1 MiB)",
    )
    run.add_argument("--strict-ignored", action="store_true")
    run.add_argument("--strict-suppressions", action="store_true")

    worktree = sub.add_parser("worktree", parents=[sub_common], help="Guard a worker's Git changes")
    actions = worktree.add_subparsers(dest="worktree_action", required=True)
    create = actions.add_parser("create", parents=[sub_common])
    create.add_argument("--repo-root", type=Path, default=Path())
    create.add_argument("--job-id")
    create.add_argument("--owned-path", "--owned", action="append", required=True)
    create.add_argument("--locked-test-path", "--locked-test", action="append", default=[])
    create.add_argument("--allow-symlinks", action="store_true")
    create.add_argument("--allow-submodules", action="store_true")
    create.add_argument("--strict-ignored", action="store_true")
    create.add_argument("--strict-suppressions", action="store_true")
    for action in ("check", "patch", "clean"):
        command = actions.add_parser(action, parents=[sub_common])
        command.add_argument("--job-dir", type=Path, required=True)
        if action != "clean":
            command.add_argument("--worker-exit-code", type=int)
            command.add_argument("--allow-skip-delta", action="store_true")
            command.add_argument("--allow-suppression-delta", action="store_true")
        if action == "patch":
            command.add_argument("--allow-advanced-head", action="store_true")

    wt_parser = sub.add_parser(
        "wt",
        parents=[sub_common],
        help="Manage same-mount parallel Git worktrees with CoW bootstrap",
    )
    wt_actions = wt_parser.add_subparsers(dest="wt_action", required=True)

    wt_create = wt_actions.add_parser(
        "create",
        parents=[sub_common],
        help="Create an isolated same-mount Git worktree",
    )
    wt_create.add_argument(
        "--stamp", default=None, help="Explicit worktree stamp (auto-generated if omitted)"
    )
    wt_create.add_argument("--lease-id", default=None, help="SQLite lease ID to bind to this worktree")
    wt_create.add_argument(
        "--branch-prefix", default="agent", help="Branch prefix for the worktree branch (default: agent)"
    )
    wt_create.add_argument(
        "--allow",
        dest="allow_csv",
        default=None,
        help="Comma-separated allowlist of repo-relative paths to CoW-copy (overrides default + .wtallow)",
    )
    wt_create.add_argument(
        "--no-sync", action="store_true", default=False, help="Skip automatic uv sync bootstrap"
    )

    wt_diff = wt_actions.add_parser(
        "diff",
        parents=[sub_common],
        help="Emit binary diff (or --stat) of tracked + untracked changes without mutating index",
    )
    wt_diff.add_argument("stamp_or_path", help="Worktree stamp or directory path")
    wt_diff.add_argument("--stat", action="store_true", default=False, help="Emit diffstat summary")

    wt_teardown = wt_actions.add_parser(
        "teardown",
        parents=[sub_common],
        help="Snapshot dirty state, reap orphan processes, remove worktree, and prune branch",
    )
    wt_teardown.add_argument("stamp_or_path", help="Worktree stamp or directory path")
    wt_teardown.add_argument(
        "--no-backup", action="store_true", default=False, help="Skip refs/wt-backup/<stamp> snapshot"
    )
    wt_teardown.add_argument(
        "--delete-branch", action="store_true", default=False, help="Force-delete the worktree branch (-D)"
    )
    wt_teardown.add_argument(
        "--prune-merged",
        action="store_true",
        default=False,
        help="Delete worktree branch if merged or squash-merged into HEAD",
    )
    wt_teardown.add_argument(
        "--force-locked", action="store_true", default=False, help="Override git worktree lock"
    )

    wt_actions.add_parser(
        "list",
        parents=[sub_common],
        help="List active worktrees, SQLite lease status, dirty state, and backup refs",
    )

    wt_probe = wt_actions.add_parser(
        "probe",
        parents=[sub_common],
        help="Probe filesystem CoW support and UV_CACHE_DIR same-mount parity",
    )
    wt_probe.add_argument("directory", nargs="?", type=Path, default=None, help="Directory to probe")

    p_run = sub.add_parser(
        "run",
        parents=[sub_common],
        help="Run a single headless worker shim inside an isolated `legion wt` worktree",
    )
    p_run.add_argument(
        "run_action",
        nargs="?",
        choices=["shims"],
        default=None,
        help="Optional action: 'shims' lists available runner binaries on PATH",
    )
    p_run.add_argument(
        "--list-harnesses",
        action="store_true",
        default=False,
        help="List supported harnesses and detected binary paths on PATH",
    )
    p_run.add_argument(
        "--harness",
        choices=list(HARNESS_NAMES),
        default=None,
        help="Target CLI harness (prime, codex, claude, omp)",
    )
    p_run.add_argument("--provider", default=None, help="Optional provider hint for harness resolution")
    p_run.add_argument("--model", default=None, help="Model override (or hint for harness resolution)")
    p_run.add_argument("--effort", default=None, help="Reasoning/thinking effort level")
    p_run.add_argument("--lease-id", default=None, help="SQLite lease ID to bind and resolve provider/model")
    p_run.add_argument("--wt", default=None, help="Existing worktree stamp or path to reuse")
    p_run.add_argument("--stamp", default=None, help="Explicit worktree stamp when creating a new worktree")
    p_run.add_argument("--branch-prefix", default="agent", help="Branch prefix for new worktrees")
    p_run.add_argument("--allow", dest="allow_csv", default=None, help="Override CoW allowlist CSV")
    p_run.add_argument(
        "--no-sync", action="store_true", default=False, help="Skip uv sync on worktree create"
    )
    p_run.add_argument("--gate", dest="gate_cmd", default=None, help="Verification gate command")
    p_run.add_argument("--max-turns", type=int, default=15, help="Max autonomous turns (default: 15)")
    p_run.add_argument("--timeout-sec", type=float, default=None, help="Wall-clock timeout in seconds")
    p_run.add_argument("--prompt", default=None, help="Inline task prompt")
    p_run.add_argument("--prompt-file", type=Path, default=None, help="File containing task prompt")
    p_run.add_argument(
        "--raw-prompt",
        action="store_true",
        default=False,
        help="Do not append the standard worktree containment trailer",
    )

    return parser


def _print_json(payload: dict[str, Any]) -> None:
    print(json.dumps(payload, indent=2))


def _format_pct(bps: int | None) -> str:
    pct = bps_to_pct(bps)
    return "n/a" if pct is None else f"{pct * 100:.1f}%"


def _render_quota_text(result: QuotaResult) -> None:
    print(f"Quota snapshot @ {format_utc(result.polled_at_utc)}")
    if not result.providers:
        print("  (no cloud providers queried)")
    for provider, snap in result.providers.items():
        reset_wk = format_utc(snap.reset_wk_at_utc) if snap.reset_wk_at_utc else "n/a"
        print(
            f"  {provider.value:<7} status={snap.status.value:<11} "
            f"used_wk={_format_pct(snap.used_wk_bps):<6} "
            f"rem_wk={_format_pct(snap.remaining_wk_bps):<6} "
            f"used_5h={_format_pct(snap.used_5h_bps):<6} "
            f"reset_wk={reset_wk}"
        )
    for warning in result.warnings:
        print(f"warning: {warning}", file=sys.stderr)


def _render_record_text(result: RecordResult) -> None:
    lease_str = result.lease_state.value if result.lease_state is not None else "none"
    print(f"Recorded {result.event} {result.event_id} -> {result.log_path} (lease={lease_str})")


def _render_route_text(decision: RouteDecision) -> None:
    if decision.selected is not None:
        sel = decision.selected
        print(
            f"{decision.decision}: provider={sel.provider.value} model={sel.model} "
            f"alias={sel.harness_alias!r} effort={sel.effort} "
            f"dispatch={decision.dispatch_id or 'none'} lease={decision.lease_id or 'none'}"
        )
    else:
        print(f"{decision.decision}: no eligible provider")
        for prov, cand in decision.candidates.items():
            print(f"  {prov.value:<7} excluded={','.join(cand.excluded_reasons)}")
    for warning in decision.warnings:
        print(f"warning: {warning}", file=sys.stderr)


def _run_route(service: LegionService, args: argparse.Namespace, default_ttl: int) -> int:
    author = None if args.author_provider == "none" else Provider(args.author_provider)
    req = RouteRequest(
        campaign_id=args.campaign_id,
        task_id=args.task_id,
        attempt_id=args.attempt_id,
        kind=TaskKind(args.kind),
        sensitivity=Sensitivity(args.sensitivity),
        assurance_tier=AssuranceTier(args.assurance_tier),
        author_provider=author,
        est_tokens=args.est_tokens,
        est_5h_bps=args.est_5h_bps,
        est_wk_bps=args.est_wk_bps,
        allow_prime=not bool(args.exclude_prime),
        requires_shell=False if args.no_shell_required else None,
        lease_ttl_sec=args.lease_ttl if args.lease_ttl is not None else default_ttl,
        refresh=bool(args.refresh),
        dry_run=bool(args.dry_run),
        profile=args.profile,
        author_model=args.author_model,
        author_dispatch_id=args.author_dispatch_id,
        egress_scope=tuple(args.egress_scope),
    )
    if getattr(args, "explain", False):
        trace = service.explain_route(request=req)
        if args.as_json:
            _print_json(trace.to_dict())
        else:
            print(
                f"Explain profile={trace.profile} ({trace.profile_fingerprint}) "
                f"tier={trace.assurance_tier} kind={trace.kind} sensitivity={trace.sensitivity}"
            )
            print(
                f"  selected={trace.selected_model or 'none'} "
                f"adapter={trace.selected_adapter or 'none'} provider={trace.selected_provider or 'none'}"
            )
            for c in trace.candidates:
                status = "ELIGIBLE" if c.eligible else f"REJECTED({','.join(c.rejection_reasons)})"
                print(f"  - {c.adapter:<7} {c.model:<24} {status}")
        return EXIT_OK if trace.selected_model is not None else EXIT_NO_ELIGIBLE_PROVIDER

    decision = service.route(req)
    if args.as_json:
        _print_json(decision.to_dict())
    else:
        _render_route_text(decision)
    if decision.selected is not None:
        return EXIT_OK
    return EXIT_QUOTA_UNAVAILABLE if decision.all_quota_unavailable else EXIT_NO_ELIGIBLE_PROVIDER


def _render_report_text(report: ReportResult) -> None:
    cost_hdr = f", cost=${report.total_cost_usd:.4f}" if report.total_cost_usd is not None else ""
    print(
        f"Legion Telemetry Report (provider={report.provider_filter}, "
        f"tokens={report.total_tokens:,}{cost_hdr}, corrupt_records={report.corrupt_records})"
    )
    print("  By (provider, model, kind):")
    if not report.by_slice:
        print("    (no attempt records in window)")
    for s in report.by_slice:
        fp_str = (
            f"{s.first_pass_acceptance_rate * 100:.1f}%"
            if s.first_pass_acceptance_rate is not None
            else "n/a"
        )
        tok_str = f"{s.total_tokens:,}" if s.total_tokens > 0 else "n/a"
        share_str = f"{s.share_of_total_tokens * 100:.1f}%" if s.share_of_total_tokens is not None else "n/a"
        tpa_str = f"{s.tokens_per_accepted_task:,.0f}" if s.tokens_per_accepted_task is not None else "n/a"
        cache_str = f"{s.cache_hit_rate * 100:.1f}%" if s.cache_hit_rate is not None else "n/a"
        print(
            f"    {s.provider:<7} {s.model:<24} {s.kind:<19} "
            f"tasks={s.total_tasks} acc={s.accepted_tasks} "
            f"first_pass={fp_str} "
            f"avg_corr={s.avg_correction_cycles:.2f} avg_stall={s.avg_stall_retries:.2f} "
            f"tokens={tok_str} share={share_str} tok/acc={tpa_str} cache={cache_str}"
        )
    print("  Weekly Burn (by reset interval):")
    if not report.weekly_burn:
        print("    (no quota snapshots in window)")
    for w in report.weekly_burn:
        hit = (
            f"{w.reserve_floor_hit_day} ({w.reserve_floor_hit_at_utc})"
            if w.reserve_floor_hit_day
            else "never"
        )
        burn_str = f"{w.observed_burn_wk_pct * 100:.1f}%" if w.observed_burn_wk_pct is not None else "n/a"
        per_task = (
            f"{w.wk_pct_per_accepted_task * 100:.2f}%" if w.wk_pct_per_accepted_task is not None else "n/a"
        )
        floor_pct = w.reserve_floor_used_bps / 100.0
        print(
            f"    {w.provider:<7} reset={w.reset_wk_at} "
            f"peak={w.peak_used_wk_pct * 100:.1f}% burn={burn_str} "
            f"floor_{floor_pct:.0f}%_hit={hit} acc={w.accepted_tasks} burn/task={per_task}"
        )
    wt = report.worktrees
    if wt.creates or wt.teardowns:
        c_ms = f"{wt.avg_create_ms:.1f}ms" if wt.avg_create_ms is not None else "n/a"
        t_ms = f"{wt.avg_teardown_ms:.1f}ms" if wt.avg_teardown_ms is not None else "n/a"
        print(
            f"  Worktrees (`legion wt`): creates={wt.creates} (cow={wt.cow_supported_creates}, "
            f"uv_remap={wt.uv_cache_remapped_creates}, avg={c_ms}) "
            f"teardowns={wt.teardowns} (backups={wt.backups_created}, "
            f"branches_deleted={wt.branches_deleted}, reaped={wt.reaped_pids_total}, avg={t_ms})"
        )
    runs = report.runs
    if runs.total_runs:
        r_ms = f"{runs.avg_duration_ms:.1f}ms" if runs.avg_duration_ms is not None else "n/a"
        print(
            f"  Runs (`legion run`): total={runs.total_runs} worker_ok={runs.worker_ok} "
            f"gate_passed={runs.gate_passed} gate_failed={runs.gate_failed} "
            f"timed_out={runs.timed_out} avg={r_ms}"
        )


def _run_report(service: LegionService, args: argparse.Namespace) -> int:
    prov = None if args.provider == "all" else Provider(args.provider)
    res = service.report(
        since=args.since,
        until=args.until,
        provider=prov,
        campaign_id=args.campaign_id,
    )
    if args.as_json:
        _print_json(res.to_dict())
    else:
        _render_report_text(res)
    return EXIT_OK


def _run_lease(service: LegionService, args: argparse.Namespace) -> int:
    if args.lease_action == "renew":
        lease = service.renew_lease(args.lease_id, extend_sec=args.extend_sec)
    elif args.lease_action == "cancel":
        lease = service.cancel_lease(args.lease_id, reason=args.reason)
    else:
        raise InvalidInputError(f"Unsupported lease action: {args.lease_action}")
    if args.as_json:
        _print_json({"schema_version": SCHEMA_VERSION, "lease": lease.to_dict()})
    else:
        print(
            f"Lease {lease.lease_id}: state={lease.state.value} "
            f"provider={lease.provider.value} expires={format_utc(lease.expires_at_utc)}"
        )
    return EXIT_OK


def _run_quota(service: LegionService, args: argparse.Namespace) -> int:
    providers: tuple[QuotaProvider, ...]
    if args.provider == "all":
        providers = (QuotaProvider.GOOGLE, QuotaProvider.OPENAI)
    else:
        providers = (QuotaProvider(args.provider),)

    result = service.get_quota(
        providers=providers,
        sensitivity=Sensitivity(args.sensitivity),
        refresh=bool(args.refresh),
    )
    if args.as_json:
        _print_json(result.to_dict())
    else:
        _render_quota_text(result)
    return EXIT_QUOTA_UNAVAILABLE if result.all_unavailable else EXIT_OK


def _render_exec_text(result: ExecResult) -> None:
    disp = result.dispatch
    lease_str = result.lease_state.value if result.lease_state is not None else "none"
    outcome_str = result.recorded_outcome.value if result.recorded_outcome is not None else "deferred"
    print(
        f"Exec {disp.dispatch_id}: state={disp.state.value} provider={disp.provider.value} "
        f"exit_code={result.child_exit_code} duration={result.duration_sec:.2f}s "
        f"lease={lease_str} outcome={outcome_str}"
    )
    if result.spawn_error:
        print(f"error: spawn failed: {result.spawn_error}", file=sys.stderr)


def _run_exec(service: LegionService, args: argparse.Namespace, passthrough_cmd: list[str]) -> int:
    if not passthrough_cmd:
        raise InvalidInputError(
            "Missing worker command after '--' (e.g. legion exec --dispatch-id ... -- cmd)"
        )
    if args.dispatch_id is None and args.lease_id is None:
        raise InvalidInputError("Either --dispatch-id or --lease-id is required for `legion exec`")
    result = service.exec_dispatch(
        cmd=passthrough_cmd,
        dispatch_id=args.dispatch_id,
        lease_id=args.lease_id,
        cwd=args.cwd,
        timeout_sec=args.timeout_sec,
        on_zero=args.on_zero,
        log_file=args.log_file,
        stdout_to_stderr=bool(args.as_json),
    )
    if args.as_json:
        _print_json(result.to_dict())
    else:
        _render_exec_text(result)
    return EXIT_OK if result.succeeded else EXIT_EXEC_FAILED


def _run_record(service: LegionService, args: argparse.Namespace, clock: SystemClock) -> int:
    now = clock.now_utc()
    event_id = args.event_id or str(uuid.uuid4())

    if args.event == "attempt":
        campaign_id = args.campaign_id
        task_id = args.task_id
        attempt_id = args.attempt_id
        provider_raw = args.provider
        model = args.model
        kind_raw = args.kind
        lease_id = args.lease_id
        role = args.role
        effort = args.effort
        input_tokens = args.input_tokens
        cached_input_tokens = args.cached_input_tokens
        output_tokens = args.output_tokens
        reasoning_tokens = args.reasoning_tokens
        total_tokens = args.total_tokens
        duration_sec = args.duration_sec
        cost_usd = args.cost_usd

        if args.dispatch_id is not None:
            disp = service.get_dispatch(dispatch_id=args.dispatch_id)
            mismatches = [
                name
                for name, provided, expected in (
                    ("--campaign-id", campaign_id, disp.campaign_id),
                    ("--task-id", task_id, disp.task_id),
                    ("--attempt-id", attempt_id, disp.attempt_id),
                    ("--provider", provider_raw, disp.provider.value),
                    ("--model", model, disp.model),
                    ("--kind", kind_raw, disp.kind.value),
                    ("--lease-id", lease_id, disp.lease_id),
                )
                if provided is not None and provided != expected
            ]
            if mismatches:
                raise InvalidInputError(
                    f"Flags {', '.join(mismatches)} conflict with dispatch {args.dispatch_id!r}"
                )
            campaign_id = disp.campaign_id
            task_id = disp.task_id
            attempt_id = disp.attempt_id
            provider_raw = disp.provider.value
            model = disp.model
            kind_raw = disp.kind.value
            lease_id = disp.lease_id
            role = role if role is not None else disp.role
            effort = effort if effort is not None else disp.effort
            if input_tokens is None and disp.input_tokens is not None:
                input_tokens = disp.input_tokens
            if cached_input_tokens is None and disp.cached_input_tokens is not None:
                cached_input_tokens = disp.cached_input_tokens
            if output_tokens is None and disp.output_tokens is not None:
                output_tokens = disp.output_tokens
            if reasoning_tokens is None and disp.reasoning_tokens is not None:
                reasoning_tokens = disp.reasoning_tokens
            if total_tokens is None and disp.total_tokens is not None:
                total_tokens = disp.total_tokens
            if duration_sec is None and disp.duration_sec is not None:
                duration_sec = disp.duration_sec
            if cost_usd is None and disp.cost_usd is not None:
                cost_usd = disp.cost_usd

        missing = [
            flag
            for flag, val in (
                ("--campaign-id", campaign_id),
                ("--task-id", task_id),
                ("--kind", kind_raw),
                ("--attempt-id", attempt_id),
                ("--provider", provider_raw),
                ("--model", model),
                ("--outcome", args.outcome),
            )
            if not val
        ]
        if missing:
            raise InvalidInputError(f"Missing required flags for --event attempt: {', '.join(missing)}")

        has_metrics = any(
            x is not None
            for x in (
                input_tokens,
                cached_input_tokens,
                output_tokens,
                reasoning_tokens,
                total_tokens,
                duration_sec,
                cost_usd,
            )
        )
        m_status = (
            MeasurementStatus(args.measurement_status)
            if args.measurement_status is not None
            else (MeasurementStatus.MEASURED if has_metrics else MeasurementStatus.UNAVAILABLE)
        )
        attempt_event = AttemptEvent(
            event_id=event_id,
            recorded_at_utc=now,
            campaign_id=campaign_id,
            task_id=task_id,
            attempt_id=attempt_id,
            provider=Provider(provider_raw),
            model=model,
            kind=TaskKind(kind_raw),
            outcome=Outcome(args.outcome),
            lease_id=lease_id,
            slice_name=args.slice_name,
            role=role,
            effort=effort,
            measurement_status=m_status,
            input_tokens=input_tokens,
            cached_input_tokens=cached_input_tokens,
            output_tokens=output_tokens,
            reasoning_tokens=reasoning_tokens,
            total_tokens=total_tokens,
            duration_sec=duration_sec,
            cost_usd=cost_usd,
            notes=args.notes,
        )
        result = service.record_attempt(attempt_event)
    else:
        if args.dispatch_id is not None:
            raise InvalidInputError("--dispatch-id is only supported for --event attempt")
        missing_task = [
            flag
            for flag, val in (
                ("--campaign-id", args.campaign_id),
                ("--task-id", args.task_id),
                ("--kind", args.kind),
                ("--status", args.status),
            )
            if not val
        ]
        if missing_task:
            raise InvalidInputError(f"Missing required flags for --event task: {', '.join(missing_task)}")
        task_event = TaskEvent(
            event_id=event_id,
            recorded_at_utc=now,
            campaign_id=args.campaign_id,
            task_id=args.task_id,
            kind=TaskKind(args.kind),
            status=TaskStatus(args.status),
            final_provider=Provider(args.final_provider) if args.final_provider else None,
            final_model=args.final_model,
            slice_name=args.slice_name,
            notes=args.notes,
        )
        result = service.record_task(task_event)

    if args.as_json:
        _print_json(result.to_dict())
    else:
        _render_record_text(result)
    return EXIT_OK


def _run_decide(state_dir: Path, args: argparse.Namespace) -> int:
    payload = execute_decide_command(
        route_id=args.route_id,
        questions_path=args.questions,
        state_file=args.state,
        state_json=args.state_json,
        lockfile_path=args.lockfile,
        raw_mode=args.raw,
        sensitivity=Sensitivity(args.sensitivity),
        timeout_sec=args.timeout_sec,
        telemetry_path=state_dir / "telemetry" / "decisions.jsonl",
    )
    if args.as_json:
        _print_json(payload)
    else:
        print(
            f"Decision route={payload['route_id']} model={payload['model_version_id']} "
            f"tokens={payload['input_tokens']} calibrated={payload['calibrated']}"
        )
        gates = payload["gates"]
        if gates is not None:
            for kind in ("nouls", "choices", "scores"):
                for q_id, gate in gates[kind].items():
                    print(f"  {kind[:-1]}:{q_id} -> {gate['outcome']}")
    return EXIT_OK


def _run_calibrate(args: argparse.Namespace) -> int:
    q_hash = (
        args.question_prompt_hash
        if args.question_prompt_hash is not None
        else load_questions_file(args.questions).question_prompt_hash
    )
    traces = load_labeled_traces(args.traces)
    report = calibrate_traces(
        traces,
        route_id=args.route_id,
        question_prompt_hash=q_hash,
        model_version_id=args.model_version_id,
        max_escalation_rate=args.max_escalation_rate,
        choice_tau_confidence=args.choice_tau_confidence,
        score_tau_confidence=args.score_tau_confidence,
        enforce_ece_bound=True,
    )
    out_path = write_lockfile(
        report.lockfile,
        args.out_dir / lockfile_filename(args.route_id, args.model_version_id),
    )
    if args.as_json:
        _print_json(
            {
                "schema_version": SCHEMA_VERSION,
                "lockfile_path": str(out_path),
                "lockfile": lockfile_to_dict(report.lockfile),
                "brier_score": report.brier_score,
                "selected_operating_point": {
                    "tau_low": report.selected_operating_point.tau_low,
                    "tau_high": report.selected_operating_point.tau_high,
                    "escalation_rate": report.selected_operating_point.escalation_rate,
                    "auto_accuracy": report.selected_operating_point.auto_accuracy,
                },
            }
        )
    else:
        print(f"Wrote calibration lockfile: {out_path}")
        print(
            f"N={report.lockfile.n_samples} | ECE={report.lockfile.ece_measured:.4f} | "
            f"Brier={report.brier_score:.4f} | "
            f"tau_low={report.selected_operating_point.tau_low} | "
            f"tau_high={report.selected_operating_point.tau_high}"
        )
        print(format_reliability_table(report.reliability_bins))
    return EXIT_OK


def _render_job(payload: dict[str, Any], *, as_json: bool) -> None:
    if as_json:
        _print_json({"schema_version": SCHEMA_VERSION, **payload})
    else:
        for key, value in payload.items():
            print(f"{key} {value}")


def _run_worker(args: argparse.Namespace, clock: SystemClock) -> int:
    try:
        if args.task_file is not None:
            task = args.task_file.read_text(encoding="utf-8")
        elif sys.stdin.isatty():
            raise InvalidInputError("Provide a task via --task-file or stdin")
        else:
            task = sys.stdin.read()
    except (OSError, UnicodeError) as exc:
        raise InvalidInputError(f"Cannot read worker task: {exc}") from exc

    if len(args.attach_gate_json) > 1:
        raise InvalidInputError("Only one Gate G1 report is supported")
    evidence = ReviewEvidence(tuple(args.attach_screenshot), next(iter(args.attach_gate_json), None))
    state_dir = resolve_state_dir(args.state_dir)
    if args.dispatch_id is not None or args.lease_id is not None:
        config = load_config(args.config)
        service = LegionService(
            config=config, state_dir=state_dir, clock=clock, shims_dir=resolve_shims_dir(args.config)
        )
        result = service.run_worker_dispatch(
            repo_root=args.repo,
            provider=args.provider,
            mode=args.mode,
            task=task,
            evidence=evidence,
            dispatch_id=args.dispatch_id,
            lease_id=args.lease_id,
            owned_paths=args.owned,
            locked_test_paths=args.locked_test,
            model=args.model,
            effort=args.effort,
            gate_cmd=args.gate,
            max_turns=args.max_turns,
            timeout_sec=args.timeout_sec,
            strict_ignored=args.strict_ignored,
            strict_suppressions=args.strict_suppressions,
            on_zero=args.on_zero,
        )
    else:
        config = load_config(args.config)
        adapter = config.get_adapter(args.provider)
        args.model = args.model or adapter.default_model
        shims = load_active_shims(resolve_shims_dir(args.config))
        from legion.domain.taxonomy import resolve_canonical_model
        from legion.routing.policy import check_adapter_and_model_policy

        pol = check_adapter_and_model_policy(
            config=config,
            profile=config.get_profile(),
            adapter_name=args.provider,
            mode=args.mode,
            raw_model=args.model,
            shims=shims,
            sensitivity=Sensitivity.NONSENSITIVE,
            assurance_tier=AssuranceTier.STANDARD,
            kind=TaskKind.IMPLEMENTATION if args.mode == "implement" else TaskKind.CODE_REVIEW,
            requires_shell=(args.mode == "implement" and not args.no_shell_required),
            author_model=resolve_canonical_model(args.author_model),
        )
        if not pol.eligible:
            raise InvalidInputError(f"Direct worker run blocked by policy: {','.join(pol.rejection_reasons)}")
        scratch_env = build_scratch_env(config, repo_path=args.repo)
        result = run_worker(
            adapter=adapter,
            shims=shims,
            repo_root=args.repo,
            state_dir=state_dir,
            provider=args.provider,
            mode=args.mode,
            task=task,
            evidence=evidence,
            owned_paths=args.owned,
            locked_test_paths=args.locked_test,
            model=args.model,
            effort=args.effort,
            gate_cmd=args.gate,
            max_turns=args.max_turns,
            timeout_sec=args.timeout_sec,
            strict_ignored=args.strict_ignored,
            strict_suppressions=args.strict_suppressions,
            extra_env=scratch_env,
        )
    _render_job(asdict(result), as_json=args.as_json)
    if result.exit_code != 0 or result.timed_out or result.spawn_error is not None:
        return EXIT_EXEC_FAILED
    if result.mode == "implement" and (result.check_result is None or not result.check_result.ok):
        return EXIT_POLICY_VIOLATION
    return EXIT_OK


def _run_worktree(args: argparse.Namespace) -> int:
    exit_code = EXIT_OK
    if args.worktree_action == "create":
        job_dir, policy = create_worktree_job(
            args.repo_root,
            resolve_state_dir(args.state_dir),
            args.owned_path,
            args.locked_test_path,
            job_id=args.job_id,
            allow_symlinks=args.allow_symlinks,
            allow_submodules=args.allow_submodules,
            strict_ignored=args.strict_ignored,
            strict_suppressions=args.strict_suppressions,
        )
        payload = {**asdict(policy), "job_dir": str(job_dir)}
    elif args.worktree_action == "check":
        result = check_worktree(
            args.job_dir,
            worker_exit_code=args.worker_exit_code,
            allow_skip_delta=args.allow_skip_delta,
            allow_suppression_delta=args.allow_suppression_delta,
        )
        payload = asdict(result)
        if not result.ok:
            exit_code = EXIT_POLICY_VIOLATION
    elif args.worktree_action == "patch":
        payload = asdict(
            extract_patch(
                args.job_dir,
                worker_exit_code=args.worker_exit_code,
                allow_advanced_head=args.allow_advanced_head,
                allow_skip_delta=args.allow_skip_delta,
                allow_suppression_delta=args.allow_suppression_delta,
            )
        )
    else:
        clean_worktree(args.job_dir)
        payload = {"job_dir": str(args.job_dir), "ok": True}
    _render_job(payload, as_json=args.as_json)
    return exit_code


def _run_wt(args: argparse.Namespace) -> int:
    state_dir = resolve_state_dir(args.state_dir)
    cfg = load_config(args.config)
    if args.wt_action == "create":
        scratch_env = build_scratch_env(cfg)
        res = create_wt(
            stamp=args.stamp,
            lease_id=args.lease_id,
            branch_prefix=args.branch_prefix,
            allow_csv=args.allow_csv,
            no_sync=bool(args.no_sync),
            state_dir=state_dir,
            wt_base_dir=cfg.wt_base_dir,
            scratch_env=scratch_env,
        )
        if args.as_json:
            _print_json(res.to_dict())
        else:
            print(res.wt_dir)
        return EXIT_OK

    if args.wt_action == "diff":
        raw = diff_wt(args.stamp_or_path, stat_only=bool(args.stat), wt_base_dir=cfg.wt_base_dir)
        if hasattr(sys.stdout, "buffer"):
            sys.stdout.buffer.write(raw)
            sys.stdout.buffer.flush()
        else:
            sys.stdout.write(raw.decode("utf-8", errors="replace"))
        return EXIT_OK

    if args.wt_action == "teardown":
        td = teardown_wt(
            args.stamp_or_path,
            no_backup=bool(args.no_backup),
            delete_branch=bool(args.delete_branch),
            prune_merged=bool(args.prune_merged),
            force_locked=bool(args.force_locked),
            state_dir=state_dir,
            wt_base_dir=cfg.wt_base_dir,
        )
        if args.as_json:
            _print_json(td.to_dict())
        else:
            bkp = td.backup_ref or "none"
            print(
                f"Torn down {td.wt_dir} (backup={bkp}, reaped={len(td.reaped_pids)}, "
                f"branch_deleted={td.branch_deleted})"
            )
        return EXIT_OK

    if args.wt_action == "list":
        listed = list_wt(state_dir=state_dir)
        if args.as_json:
            _print_json(listed.to_dict())
        else:
            for item in listed.worktrees:
                flags: list[str] = []
                if item.dirty:
                    flags.append("dirty")
                if item.locked:
                    flags.append("locked")
                if item.lease_id:
                    flags.append(f"lease={item.lease_id}:{item.lease_state}")
                flag_str = f" [{' '.join(flags)}]" if flags else ""
                print(f"{item.path}  {item.branch or '(detached)'}{flag_str}")
            if listed.backup_refs:
                print("Backup refs:")
                for ref in listed.backup_refs:
                    print(f"  {ref}")
        return EXIT_OK

    if args.wt_action == "probe":
        probe = probe_cow(args.directory)
        if args.as_json:
            _print_json({"schema_version": SCHEMA_VERSION, **probe.to_dict()})
        else:
            print(
                f"dir={probe.directory} fs_dev={probe.fs_dev} "
                f"mechanism={probe.mechanism} cow_supported={probe.cow_supported} "
                f"uv_cache_dir={probe.uv_cache_dir} uv_cache_same_mount={probe.uv_cache_same_mount}"
            )
        return EXIT_OK

    raise InvalidInputError(f"Unsupported wt action: {args.wt_action}")


def _run_shim_command(args: argparse.Namespace) -> int:
    if args.run_action == "shims" or args.list_harnesses:
        infos = discover_shims()
        if args.as_json:
            _print_json({"schema_version": SCHEMA_VERSION, "shims": [i.to_dict() for i in infos]})
        else:
            for info in infos:
                status = "available" if info.available else "missing"
                ver = f" ({info.version})" if info.version else ""
                print(
                    f"  {info.harness:<7} binary={info.binary:<12} status={status:<9} "
                    f"path={info.path or '-'}{ver}"
                )
        return EXIT_OK

    if args.prompt is not None and args.prompt_file is not None:
        raise InvalidInputError("Specify at most one of --prompt or --prompt-file")
    try:
        if args.prompt is not None:
            prompt_text = str(args.prompt)
        elif args.prompt_file is not None:
            prompt_text = args.prompt_file.read_text(encoding="utf-8")
        elif sys.stdin.isatty():
            raise InvalidInputError("Provide a task prompt via stdin, --prompt, or --prompt-file")
        else:
            prompt_text = sys.stdin.read()
    except (OSError, UnicodeError) as exc:
        raise InvalidInputError(f"Cannot read task prompt: {exc}") from exc

    cfg = load_config(args.config)
    scratch_env = build_scratch_env(cfg)
    res = run_shim(
        prompt=prompt_text,
        harness=args.harness,
        provider=args.provider,
        model=args.model,
        effort=args.effort,
        lease_id=args.lease_id,
        wt=args.wt,
        stamp=args.stamp,
        branch_prefix=args.branch_prefix,
        allow_csv=args.allow_csv,
        no_sync=bool(args.no_sync),
        gate_cmd=args.gate_cmd,
        max_turns=args.max_turns,
        timeout_sec=args.timeout_sec,
        raw_prompt=bool(args.raw_prompt),
        state_dir=resolve_state_dir(args.state_dir),
        wt_base_dir=cfg.wt_base_dir,
        scratch_env=scratch_env,
    )
    if args.as_json:
        _print_json(res.to_dict())
    else:
        gate_str = "none" if res.gate_passed is None else ("true" if res.gate_passed else "false")
        print(f"stamp={res.stamp}")
        print(f"wt_dir={res.wt_dir}")
        print(f"base_sha={res.base_sha}")
        print(f"log_path={res.log_path}")
        print(f"exit_code={res.exit_code}")
        print(f"gate_passed={gate_str}")
    return res.exit_code


def main(argv: Sequence[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    has_separator = "--" in raw_argv
    if has_separator:
        sep_idx = raw_argv.index("--")
        legion_argv = raw_argv[:sep_idx]
        passthrough_cmd = raw_argv[sep_idx + 1 :]
    else:
        legion_argv = raw_argv
        passthrough_cmd = []

    as_json_hint = "--json" in legion_argv
    parser = _build_parser()
    try:
        args = parser.parse_args(legion_argv)
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else EXIT_INVALID_INPUT
    except LegionError as exc:
        if as_json_hint:
            _print_json(
                {
                    "schema_version": SCHEMA_VERSION,
                    "error": {
                        "code": exc.error_code,
                        "message": str(exc),
                        "exit_code": exc.exit_code,
                    },
                }
            )
        else:
            print(f"error [{exc.error_code}]: {exc}", file=sys.stderr)
        return exc.exit_code

    clock = SystemClock()
    try:
        if has_separator and args.command != "exec":
            raise InvalidInputError(f"Unexpected '--' passthrough command for subcommand {args.command!r}")
        if args.command == "worktree":
            return _run_worktree(args)
        if args.command == "wt":
            return _run_wt(args)
        if args.command == "run":
            return _run_shim_command(args)
        if args.command == "worker":
            return _run_worker(args, clock)
        if args.command == "config":
            if args.config_action == "scratch":
                cfg_scratch = load_config(args.config)
                scratch_path, source = resolve_scratch_dir(
                    cfg_scratch,
                    repo_path=args.repo,
                    cli_override=args.scratch_dir,
                )
                if args.as_json:
                    _print_json(
                        {
                            "scratch_dir": str(scratch_path),
                            "source": source,
                            "tmp_dir": str(scratch_path / "tmp"),
                            "handoffs_dir": str(scratch_path / "handoffs"),
                            "reviews_dir": str(scratch_path / "reviews"),
                        }
                    )
                else:
                    print(scratch_path)
                return EXIT_OK
            path = default_config_path(args.config)
            if args.as_json:
                _print_json({"config_path": str(path), "exists": path.is_file()})
            else:
                print(path)
            return EXIT_OK
        if args.command == "doctor":
            diag = run_doctor(config_path=args.config)
            if args.as_json:
                _print_json(diag)
            else:
                print(f"Legion Doctor: ok={diag['ok']} config={diag['config_path']}")
                scratch = diag.get("scratch")
                if isinstance(scratch, dict):
                    free_b = scratch.get("free_bytes")
                    free_s = f"{free_b / (1024**3):.1f}GiB" if isinstance(free_b, int) else "unknown"
                    print(
                        f"  scratch: {scratch['path']} "
                        f"(source={scratch['source']}, fs={scratch.get('fs_type') or 'unknown'}, "
                        f"writable={scratch['writable']}, free={free_s})"
                    )
                for w in diag["warnings"]:
                    print(f"  warning: {w}")
                for iss in diag["issues"]:
                    print(f"  issue: {iss}")
            return EXIT_OK if diag["ok"] else EXIT_INVALID_INPUT
        if args.command == "install":
            res = run_install(
                config_path=args.config,
                non_interactive=bool(args.non_interactive),
                approve_detected=bool(args.approve_detected),
                approve_providers=args.approve_provider,
                approve_models=args.approve_model,
                scratch_dir=args.scratch_dir,
                dry_run=bool(args.dry_run),
            )
            if args.as_json:
                _print_json(res.to_dict())
            else:
                print(f"Legion config: {res.config_path} (wrote={res.wrote_config})")
                if res.scratch_dir:
                    print(f"  scratch_dir={res.scratch_dir}")
                for a in res.adapters:
                    modes_s = ",".join(a.enabled_modes) if a.enabled else "-"
                    print(
                        f"  {a.name:<7} detected={a.executable or 'Missing':<28} "
                        f"enabled={'Yes' if a.enabled else 'No':<3} modes={modes_s}"
                    )
                for note in res.notes:
                    print(f"  note: {note}")
            return EXIT_OK
        if args.command == "adapters":
            if args.adapters_action == "list":
                cfg_opt = load_config(args.config) if default_config_path(args.config).is_file() else None
                states = discover_adapters(cfg_opt)
                if args.as_json:
                    _print_json({"adapters": [s.to_dict() for s in states]})
                else:
                    for s in states:
                        print(
                            f"  {s.name:<7} detected={s.executable or 'Missing':<28} "
                            f"enabled={'Yes' if s.enabled else 'No':<3} modes={','.join(s.enabled_modes)}"
                        )
                return EXIT_OK
            modes_list = (
                [m.strip() for m in args.modes.split(",") if m.strip()]
                if getattr(args, "modes", None)
                else None
            )
            path = set_adapter_enabled(
                adapter_name=args.name,
                enabled=(args.adapters_action == "enable"),
                modes=modes_list,
                config_path=args.config,
            )
            if args.as_json:
                _print_json(
                    {
                        "adapter": args.name,
                        "enabled": args.adapters_action == "enable",
                        "config_path": str(path),
                    }
                )
            else:
                print(f"Updated {args.name} -> enabled={args.adapters_action == 'enable'} in {path}")
            return EXIT_OK
        config = load_config(args.config)
        state_dir = resolve_state_dir(args.state_dir)
        if args.command == "profiles":
            if args.profiles_action == "list":
                payload = {
                    "default_profile": config.default_profile,
                    "profiles": [
                        {"name": p.name, "description": p.description, "fingerprint": p.fingerprint()}
                        for p in config.profiles.values()
                    ],
                }
                if args.as_json:
                    _print_json(payload)
                else:
                    for p in config.profiles.values():
                        mark = "*" if p.name == config.default_profile else " "
                        print(f" {mark} {p.name:<18} {p.fingerprint()}  {p.description}")
                return EXIT_OK
            prof = config.get_profile(args.name)
            data = {**prof.to_dict(), "fingerprint": prof.fingerprint()}
            if args.as_json:
                _print_json(data)
            else:
                print(json.dumps(data, indent=2))
            return EXIT_OK
        if args.command == "failures":
            if args.export_sig:
                md = export_failure_report_markdown(state_dir, args.export_sig)
                print(md)
                return EXIT_OK
            rows = summarize_failures(state_dir, min_count=args.min_count)
            if args.as_json:
                _print_json({"failures": rows})
            else:
                if not rows:
                    print("No classified failures recorded.")
                for r in rows:
                    shim_tag = " [SHIM PROPOSED]" if r["shim_proposal"] else ""
                    print(
                        f"  {r['signature']} count={r['count']} {r['failure_class']} "
                        f"{r['provider']}/{r['model']} ({r['mode']}){shim_tag}"
                    )
            return EXIT_OK
        if args.command == "shim":
            if args.shim_action == "list":
                proposals = [
                    r["shim_proposal"]
                    for r in summarize_failures(state_dir, min_count=3)
                    if r["shim_proposal"] is not None
                ]
                if args.as_json:
                    _print_json({"proposals": proposals})
                else:
                    if not proposals:
                        print("No actionable shim proposals (requires >= 3 occurrences).")
                    for p in proposals:
                        print(f"=== {p['signature']} ({p['failure_class']}, {p['occurrences']}x) ===")
                        print(f"Rationale: {p['rationale']}")
                        print(p["shim_toml"])
                return EXIT_OK
            applied_path = apply_proposed_shim(
                state_dir=state_dir,
                shims_dir=resolve_shims_dir(args.config),
                signature=args.signature,
            )
            if args.as_json:
                _print_json({"applied": True, "path": str(applied_path), "signature": args.signature})
            else:
                print(f"Applied shim {args.signature} -> {applied_path}")
            return EXIT_OK
        service = LegionService(
            config=config, state_dir=state_dir, clock=clock, shims_dir=resolve_shims_dir(args.config)
        )
        if args.command == "sessions":
            sess = service.list_sessions()
            if args.as_json:
                _print_json(sess)
            else:
                print(
                    f"Active sessions @ {sess['as_of_utc']}: "
                    f"leases={len(sess['active_leases'])}, "
                    f"dispatches={len(sess['active_dispatches'])}, "
                    f"cooldowns={len(sess['active_cooldowns'])}"
                )
            return EXIT_OK
        if args.command == "quota":
            return _run_quota(service, args)
        if args.command == "record":
            return _run_record(service, args, clock)
        if args.command == "route":
            return _run_route(service, args, config.default_lease_ttl_sec)
        if args.command == "sensitivity":
            if args.sensitivity_action == "show":
                sens = service.get_campaign_sensitivity(args.campaign_id)
                if args.as_json:
                    _print_json(
                        {
                            "schema_version": SCHEMA_VERSION,
                            "campaign_id": args.campaign_id,
                            "sensitivity": sens.value if sens is not None else None,
                        }
                    )
                else:
                    print(
                        f"Campaign {args.campaign_id}: sensitivity={sens.value if sens is not None else 'unbound'}"
                    )
                return EXIT_OK
            rec = service.reclassify_campaign_sensitivity(
                campaign_id=args.campaign_id,
                target=Sensitivity(args.target_sensitivity),
                reason=args.reason,
                scope_paths=args.scope,
            )
            if args.as_json:
                _print_json({"schema_version": SCHEMA_VERSION, **rec.to_dict()})
            else:
                print(
                    f"Reclassified {rec.campaign_id}: {rec.previous_sensitivity.value} -> "
                    f"{rec.new_sensitivity.value} ({rec.auth_id})"
                )
            return EXIT_OK
        if args.command == "egress":
            if args.egress_action == "authorize":
                eg = service.authorize_egress(
                    task_id=args.task_id,
                    deployment_id=args.deployment,
                    destination_provider=args.provider,
                    original_sensitivity=Sensitivity(args.sensitivity),
                    scope_paths=args.scope,
                    reason=args.reason,
                    ttl_sec=args.ttl_sec,
                )
                if args.as_json:
                    _print_json({"schema_version": SCHEMA_VERSION, **eg.to_dict()})
                else:
                    print(
                        f"Authorized egress {eg.auth_id}: task={eg.task_id} "
                        f"deployment={eg.deployment_id} expires={format_utc(eg.expires_at_utc)}"
                    )
                return EXIT_OK
            rev = service.revoke_egress(auth_id=args.auth_id, reason=args.reason)
            if args.as_json:
                _print_json({"schema_version": SCHEMA_VERSION, **rev})
            else:
                print(f"Revoked egress {args.auth_id}")
            return EXIT_OK
        if args.command == "lease":
            return _run_lease(service, args)
        if args.command == "report":
            return _run_report(service, args)
        if args.command == "exec":
            return _run_exec(service, args, passthrough_cmd)
        if args.command == "decide":
            return _run_decide(state_dir, args)
        if args.command == "calibrate":
            return _run_calibrate(args)
        raise InvalidInputError(f"Unsupported command: {args.command}")
    except LegionError as exc:
        if args.as_json:
            error: dict[str, Any] = {"code": exc.error_code, "message": str(exc), "exit_code": exc.exit_code}
            if isinstance(exc, WorktreePolicyError) and exc.details is not None:
                error["details"] = exc.details
            _print_json({"schema_version": SCHEMA_VERSION, "error": error})
        else:
            print(f"error [{exc.error_code}]: {exc}", file=sys.stderr)
        return exc.exit_code


if __name__ == "__main__":
    raise SystemExit(main())
