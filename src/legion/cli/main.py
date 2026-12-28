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

from legion.config import load_config, resolve_state_dir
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
    Privacy,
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
from legion.service import ExecResult, LegionService, QuotaResult, RecordResult
from legion.telemetry.reporter import ReportResult
from legion.worker import pi_policy, pi_qualification, pi_review, pi_runtime, run_worker
from legion.worktree import check_worktree, clean_worktree, create_worktree_job, extract_patch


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
    p_route.add_argument("--pi-model", help="Explicit free model, role or auto")
    p_route.add_argument("--author-model", help="Exact registered model for a Pi author")
    p_route.add_argument("--retry-of", help="Reconciled failed Pi dispatch")
    p_route.add_argument("--pivot-approval", type=Path, help="Architect-approved final corrective run")
    p_route.add_argument("--allow-role", action="append", default=[], help="Explicit auto routing grant")
    p_route.add_argument(
        "--excerpt", action="append", default=[], help="Approved public excerpt among --read paths"
    )
    p_route.add_argument("--read", action="append", default=[], help="Tracked Pi input to bind")
    p_route.add_argument("--task-file", type=Path, help="Bind the Pi task text by digest")
    p_route.add_argument("--privacy", choices=list(Privacy))
    p_route.add_argument("--parent-dispatch-id")
    p_route.add_argument("--repo", type=Path)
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
    models = worker_actions.add_parser("models", parents=[sub_common])
    models.add_argument("--privacy", choices=list(Privacy), default="private")
    models.add_argument("--model")
    models.add_argument("--offline", action="store_true")
    models.add_argument("--kind", choices=list(TaskKind), default=TaskKind.IMPLEMENTATION)
    models.add_argument("--author-provider", choices=list(Provider))
    models.add_argument("--author-model")
    qualification = worker_actions.add_parser("qualify-pi", parents=[sub_common])
    qualification.add_argument("--answers", type=Path)
    bootstrap = worker_actions.add_parser("install-pi", parents=[sub_common])
    bootstrap.add_argument("--online", action="store_true", help="Allow npm registry downloads")
    models.add_argument("--repo", type=Path)
    run = worker_actions.add_parser("run", parents=[sub_common])
    run.add_argument("--provider", choices=["prime", "codex", "agy", "pi"], required=True)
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
    run.add_argument("--read", action="append", default=[], help="Pi readable tracked path")
    run.add_argument("--owned", action="append", default=[])
    run.add_argument("--locked-test", action="append", default=[])
    run.add_argument("--model")
    run.add_argument("--effort")
    run.add_argument("--gate")
    run.add_argument("--max-turns", type=int, default=15)
    run.add_argument("--timeout-sec", type=float)
    run.add_argument("--task-file", type=Path)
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
    task_digest = None
    if args.task_file:
        try:
            with args.task_file.open("rb") as stream:
                task = stream.read(65537).decode().strip()
        except (OSError, UnicodeError) as exc:
            raise InvalidInputError("Invalid task file") from exc
        if not task or len(task.encode()) > 65536:
            raise InvalidInputError("Invalid task size")
        task_digest = pi_review.digest(task.encode())
    pivot = None
    if args.pivot_approval:
        try:
            with args.pivot_approval.open("rb") as stream:
                pivot = json.loads(stream.read(8193))
        except (ValueError, OSError) as exc:
            raise InvalidInputError("Invalid pivot approval") from exc
        if not isinstance(pivot, dict):
            raise InvalidInputError("Invalid pivot approval")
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
        pi_model=args.pi_model,
        pi_task_digest=task_digest,
        pi_reads=tuple(args.read),
        pi_excerpts=tuple(args.excerpt),
        pi_roles=tuple(args.allow_role),
        author_model=args.author_model,
        pi_retry_of=args.retry_of,
        pi_pivot=pivot,
        privacy=Privacy(args.privacy) if args.privacy else None,
        parent_dispatch_id=args.parent_dispatch_id,
        repo=str(args.repo.resolve()) if args.repo else None,
        allow_prime=not bool(args.exclude_prime),
        lease_ttl_sec=args.lease_ttl if args.lease_ttl is not None else default_ttl,
        refresh=bool(args.refresh),
        dry_run=bool(args.dry_run),
    )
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

    state_dir = resolve_state_dir(args.state_dir)
    if args.dispatch_id is not None or args.lease_id is not None:
        config = load_config(args.config)
        service = LegionService(config=config, state_dir=state_dir, clock=clock)
        result = service.run_worker_dispatch(
            repo_root=args.repo,
            provider=args.provider,
            mode=args.mode,
            task=task,
            dispatch_id=args.dispatch_id,
            lease_id=args.lease_id,
            owned_paths=args.owned,
            read_paths=args.read,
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
        if args.provider == "pi":
            raise InvalidInputError("Pi requires a routed dispatch")
        result = run_worker(
            repo_root=args.repo,
            state_dir=state_dir,
            provider=args.provider,
            mode=args.mode,
            task=task,
            owned_paths=args.owned,
            read_paths=args.read,
            locked_test_paths=args.locked_test,
            model=args.model,
            effort=args.effort,
            gate_cmd=args.gate,
            max_turns=args.max_turns,
            timeout_sec=args.timeout_sec,
            strict_ignored=args.strict_ignored,
            strict_suppressions=args.strict_suppressions,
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
        if args.command == "worker":
            if args.worker_action == "qualify-pi":
                if args.answers:
                    try:
                        with args.answers.open("rb") as stream:
                            answers = json.loads(stream.read(65537))
                    except (OSError, ValueError) as exc:
                        raise InvalidInputError("Invalid qualification answers") from exc
                    if not isinstance(answers, dict):
                        raise InvalidInputError("Invalid qualification answers")
                    _print_json(pi_qualification.score(answers))
                else:
                    cases = pi_qualification.suite()
                    _print_json(
                        {
                            "cases": cases,
                            "suite_digest": pi_review.digest(pi_review.canonical(cases).encode()),
                        }
                    )
                return EXIT_OK
            if args.worker_action == "install-pi":
                pi_runtime.install(online=args.online)
                _print_json({"sdk": pi_runtime.PIN, "ready": True})
                return EXIT_OK
            if args.worker_action == "models":
                config = load_config(args.config)
                privacy = config.effective_privacy(Privacy(args.privacy), args.repo)
                rows = pi_policy.inspect_models(
                    privacy,
                    model_id=args.model,
                    config=config,
                    offline=args.offline,
                    repo=args.repo,
                    state_dir=resolve_state_dir(args.state_dir),
                    kind=TaskKind(args.kind),
                    author=Provider(args.author_provider) if args.author_provider else None,
                    author_model=args.author_model,
                )
                _print_json({"privacy": privacy, "models": rows})
                return EXIT_OK
            return _run_worker(args, clock)
        config = load_config(args.config)
        state_dir = resolve_state_dir(args.state_dir)
        service = LegionService(config=config, state_dir=state_dir, clock=clock)
        if args.command == "quota":
            return _run_quota(service, args)
        if args.command == "record":
            return _run_record(service, args, clock)
        if args.command == "route":
            return _run_route(service, args, config.default_lease_ttl_sec)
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
