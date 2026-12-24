"""Thin argparse CLI adapter for Legion (zero business logic)."""

from __future__ import annotations

import argparse
import json
import sys
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import Any, NoReturn

from legion.config import load_config, resolve_state_dir
from legion.domain.errors import (
    EXIT_INVALID_INPUT,
    EXIT_OK,
    EXIT_QUOTA_UNAVAILABLE,
    InvalidInputError,
    LegionError,
)
from legion.domain.models import (
    SCHEMA_VERSION,
    AttemptEvent,
    MeasurementStatus,
    Outcome,
    Provider,
    QuotaProvider,
    Sensitivity,
    SystemClock,
    TaskEvent,
    TaskKind,
    TaskStatus,
    bps_to_pct,
    format_utc,
)
from legion.service import LegionService, QuotaResult, RecordResult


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
    p_record.add_argument("--campaign-id", required=True, help="Campaign identifier")
    p_record.add_argument("--task-id", required=True, help="Task identifier")
    p_record.add_argument("--kind", choices=[k.value for k in TaskKind], required=True, help="Task kind")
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


def _run_record(service: LegionService, args: argparse.Namespace, clock: SystemClock) -> int:
    now = clock.now_utc()
    event_id = args.event_id or str(uuid.uuid4())

    if args.event == "attempt":
        missing = [
            flag
            for flag, val in (
                ("--attempt-id", args.attempt_id),
                ("--provider", args.provider),
                ("--model", args.model),
                ("--outcome", args.outcome),
            )
            if not val
        ]
        if missing:
            raise InvalidInputError(f"Missing required flags for --event attempt: {', '.join(missing)}")

        has_metrics = any(
            x is not None
            for x in (
                args.input_tokens,
                args.cached_input_tokens,
                args.output_tokens,
                args.reasoning_tokens,
                args.total_tokens,
                args.duration_sec,
                args.cost_usd,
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
            campaign_id=args.campaign_id,
            task_id=args.task_id,
            attempt_id=args.attempt_id,
            provider=Provider(args.provider),
            model=args.model,
            kind=TaskKind(args.kind),
            outcome=Outcome(args.outcome),
            lease_id=args.lease_id,
            slice_name=args.slice_name,
            role=args.role,
            effort=args.effort,
            measurement_status=m_status,
            input_tokens=args.input_tokens,
            cached_input_tokens=args.cached_input_tokens,
            output_tokens=args.output_tokens,
            reasoning_tokens=args.reasoning_tokens,
            total_tokens=args.total_tokens,
            duration_sec=args.duration_sec,
            cost_usd=args.cost_usd,
            notes=args.notes,
        )
        result = service.record_attempt(attempt_event)
    else:
        if not args.status:
            raise InvalidInputError("Missing required flag for --event task: --status")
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


def main(argv: Sequence[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    as_json_hint = "--json" in raw_argv
    parser = _build_parser()
    try:
        args = parser.parse_args(raw_argv)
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
        config = load_config(args.config)
        state_dir = resolve_state_dir(args.state_dir)
        service = LegionService(config=config, state_dir=state_dir, clock=clock)
        if args.command == "quota":
            return _run_quota(service, args)
        if args.command == "record":
            return _run_record(service, args, clock)
        raise InvalidInputError(f"Unsupported command: {args.command}")
    except LegionError as exc:
        if args.as_json:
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


if __name__ == "__main__":
    raise SystemExit(main())
