"""Lazy-loaded DuckDB analytics reporter over Legion JSONL telemetry logs."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from legion.domain.errors import InvalidInputError, StorageError
from legion.domain.models import BPS_SCALE, SCHEMA_VERSION, Provider, format_utc, parse_utc

_REL_WINDOW_RE = re.compile(r"^(\d+)([dh])$")
_MAX_REL_DAYS = 36_500  # 100 years upper bound prevents timedelta OverflowError
_WEEKDAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")

_REQUIRED_ATTEMPT_STR_FIELDS = (
    "event_id",
    "recorded_at_utc",
    "campaign_id",
    "task_id",
    "attempt_id",
    "provider",
    "model",
    "kind",
    "outcome",
)


@dataclass(frozen=True)
class SliceMetrics:
    provider: str
    model: str
    kind: str
    total_tasks: int
    accepted_tasks: int
    first_pass_acceptance_rate: float | None
    avg_correction_cycles: float
    avg_stall_retries: float
    outcome_counts: dict[str, int]
    measured_attempts: int = 0
    input_tokens: int = 0
    cached_input_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    total_tokens: int = 0
    tokens_per_accepted_task: float | None = None
    cache_hit_rate: float | None = None
    share_of_total_tokens: float | None = None
    total_cost_usd: float | None = None
    avg_duration_sec: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "model": self.model,
            "kind": self.kind,
            "total_tasks": self.total_tasks,
            "accepted_tasks": self.accepted_tasks,
            "first_pass_acceptance_rate": self.first_pass_acceptance_rate,
            "avg_correction_cycles": self.avg_correction_cycles,
            "avg_stall_retries": self.avg_stall_retries,
            "outcome_counts": self.outcome_counts,
            "measured_attempts": self.measured_attempts,
            "input_tokens": self.input_tokens,
            "cached_input_tokens": self.cached_input_tokens,
            "output_tokens": self.output_tokens,
            "reasoning_tokens": self.reasoning_tokens,
            "total_tokens": self.total_tokens,
            "tokens_per_accepted_task": self.tokens_per_accepted_task,
            "cache_hit_rate": self.cache_hit_rate,
            "share_of_total_tokens": self.share_of_total_tokens,
            "total_cost_usd": self.total_cost_usd,
            "avg_duration_sec": self.avg_duration_sec,
        }


@dataclass(frozen=True)
class WeeklyBurnMetrics:
    provider: str
    reset_wk_at: str
    peak_used_wk_bps: int
    peak_used_wk_pct: float
    observed_burn_wk_pct: float | None
    reserve_floor_used_bps: int
    reserve_floor_hit_at_utc: str | None
    reserve_floor_hit_day: str | None
    accepted_tasks: int
    wk_pct_per_accepted_task: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "reset_wk_at": self.reset_wk_at,
            "peak_used_wk_bps": self.peak_used_wk_bps,
            "peak_used_wk_pct": self.peak_used_wk_pct,
            "observed_burn_wk_pct": self.observed_burn_wk_pct,
            "reserve_floor_used_bps": self.reserve_floor_used_bps,
            "reserve_floor_hit_at_utc": self.reserve_floor_hit_at_utc,
            "reserve_floor_hit_day": self.reserve_floor_hit_day,
            "accepted_tasks": self.accepted_tasks,
            "wk_pct_per_accepted_task": self.wk_pct_per_accepted_task,
            "attribution_note": "observed account burn within provider weekly reset interval",
        }


@dataclass(frozen=True)
class WorktreeReportSummary:
    creates: int = 0
    teardowns: int = 0
    cow_supported_creates: int = 0
    uv_cache_remapped_creates: int = 0
    backups_created: int = 0
    branches_deleted: int = 0
    reaped_pids_total: int = 0
    avg_create_ms: float | None = None
    avg_teardown_ms: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "creates": self.creates,
            "teardowns": self.teardowns,
            "cow_supported_creates": self.cow_supported_creates,
            "uv_cache_remapped_creates": self.uv_cache_remapped_creates,
            "backups_created": self.backups_created,
            "branches_deleted": self.branches_deleted,
            "reaped_pids_total": self.reaped_pids_total,
            "avg_create_ms": self.avg_create_ms,
            "avg_teardown_ms": self.avg_teardown_ms,
        }


@dataclass(frozen=True)
class RunReportSummary:
    total_runs: int = 0
    worker_ok: int = 0
    gate_passed: int = 0
    gate_failed: int = 0
    timed_out: int = 0
    avg_duration_ms: float | None = None
    by_harness: dict[str, int] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_runs": self.total_runs,
            "worker_ok": self.worker_ok,
            "gate_passed": self.gate_passed,
            "gate_failed": self.gate_failed,
            "timed_out": self.timed_out,
            "avg_duration_ms": self.avg_duration_ms,
            "by_harness": dict(self.by_harness) if self.by_harness else {},
        }


@dataclass(frozen=True)
class ReportResult:
    since_utc: datetime | None
    until_utc: datetime | None
    provider_filter: str
    campaign_filter: str | None
    corrupt_records: int
    reserve_floor_bps: int
    by_slice: tuple[SliceMetrics, ...]
    weekly_burn: tuple[WeeklyBurnMetrics, ...]
    total_tokens: int = 0
    total_cost_usd: float | None = None
    worktrees: WorktreeReportSummary = WorktreeReportSummary()
    runs: RunReportSummary = RunReportSummary()

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "window": {
                "since_utc": format_utc(self.since_utc) if self.since_utc is not None else None,
                "until_utc": format_utc(self.until_utc) if self.until_utc is not None else None,
                "provider": self.provider_filter,
                "campaign_id": self.campaign_filter,
            },
            "corrupt_records": self.corrupt_records,
            "reserve_floor_bps": self.reserve_floor_bps,
            "total_tokens": self.total_tokens,
            "total_cost_usd": self.total_cost_usd,
            "by_slice": [s.to_dict() for s in self.by_slice],
            "weekly_burn": [w.to_dict() for w in self.weekly_burn],
            "worktrees": self.worktrees.to_dict(),
            "runs": self.runs.to_dict(),
        }


def parse_since_window(raw: str | None, *, now_utc: datetime) -> datetime | None:
    if raw is None:
        return None
    text = raw.strip()
    m = _REL_WINDOW_RE.match(text)
    if m:
        amount = int(m.group(1))
        unit = m.group(2)
        max_amt = _MAX_REL_DAYS if unit == "d" else _MAX_REL_DAYS * 24
        if amount <= 0 or amount > max_amt:
            raise InvalidInputError(f"Relative window must be in [1, {max_amt}{unit}], got {raw!r}")
        try:
            delta = timedelta(days=amount) if unit == "d" else timedelta(hours=amount)
            return now_utc - delta
        except OverflowError as exc:
            raise InvalidInputError(f"Relative window out of range: {raw!r}") from exc
    return parse_utc(text)


def _opt_non_neg_int(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value if value >= 0 else None


def _opt_non_neg_float(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    val = float(value)
    return val if math.isfinite(val) and val >= 0.0 else None


_AttemptRow = tuple[
    int,
    str,
    str,
    str,
    str,
    str,
    str,
    str,
    str,
    str,
    int | None,
    int | None,
    int | None,
    int | None,
    int | None,
    float | None,
    float | None,
]


def _read_validated_attempts(
    path: Path,
) -> tuple[list[_AttemptRow], int]:
    if not path.is_file():
        return [], 0
    rows: list[_AttemptRow] = []
    corrupt = 0
    try:
        with path.open("rb") as fh:
            for line_no, raw_line in enumerate(fh, start=1):
                stripped = raw_line.strip()
                if not stripped:
                    continue
                try:
                    obj = json.loads(stripped.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    corrupt += 1
                    continue
                if not isinstance(obj, dict):
                    corrupt += 1
                    continue
                if not all(
                    isinstance(obj.get(k), str) and str(obj[k]).strip() for k in _REQUIRED_ATTEMPT_STR_FIELDS
                ):
                    corrupt += 1
                    continue
                try:
                    norm_ts = format_utc(parse_utc(obj["recorded_at_utc"]))
                except InvalidInputError:
                    corrupt += 1
                    continue
                inp = _opt_non_neg_int(obj.get("input_tokens"))
                cached = _opt_non_neg_int(obj.get("cached_input_tokens"))
                out = _opt_non_neg_int(obj.get("output_tokens"))
                reasoning = _opt_non_neg_int(obj.get("reasoning_tokens"))
                total = _opt_non_neg_int(obj.get("total_tokens"))
                if total is None and inp is not None and out is not None:
                    total = inp + out
                dur = _opt_non_neg_float(obj.get("duration_sec"))
                cost = _opt_non_neg_float(obj.get("cost_usd"))
                rows.append(
                    (
                        line_no,
                        obj["event_id"],
                        norm_ts,
                        obj["campaign_id"],
                        obj["task_id"],
                        obj["attempt_id"],
                        obj["provider"],
                        obj["model"],
                        obj["kind"],
                        obj["outcome"],
                        inp,
                        cached,
                        out,
                        reasoning,
                        total,
                        dur,
                        cost,
                    )
                )
    except OSError as exc:
        raise StorageError(f"Failed reading attempts log {path}: {exc}") from exc
    return rows, corrupt


def _read_validated_snapshots(
    path: Path,
) -> tuple[list[tuple[int, str, str, str, str, int, str]], int]:
    """Return validated fresh quota snapshot rows and corrupt record count."""
    if not path.is_file():
        return [], 0
    rows: list[tuple[int, str, str, str, str, int, str]] = []
    corrupt = 0
    try:
        with path.open("rb") as fh:
            for line_no, raw_line in enumerate(fh, start=1):
                stripped = raw_line.strip()
                if not stripped:
                    continue
                try:
                    obj = json.loads(stripped.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    corrupt += 1
                    continue
                if not isinstance(obj, dict):
                    corrupt += 1
                    continue
                event_id = obj.get("event_id")
                recorded_raw = obj.get("recorded_at_utc")
                provider = obj.get("provider")
                status = obj.get("status")
                if not (
                    isinstance(event_id, str)
                    and event_id.strip()
                    and isinstance(recorded_raw, str)
                    and isinstance(provider, str)
                    and provider.strip()
                    and isinstance(status, str)
                ):
                    corrupt += 1
                    continue
                try:
                    parse_utc(recorded_raw)
                except InvalidInputError:
                    corrupt += 1
                    continue

                # Only fresh, non-stale observations represent live account quota.
                if status != "fresh" or obj.get("stale") is True or obj.get("error") is not None:
                    continue

                polled_raw = obj.get("polled_at_utc")
                used_wk_bps = obj.get("used_wk_bps")
                reset_wk_raw = obj.get("reset_wk_at")
                if (
                    not isinstance(polled_raw, str)
                    or isinstance(used_wk_bps, bool)
                    or not isinstance(used_wk_bps, int)
                    or not (0 <= used_wk_bps <= BPS_SCALE)
                    or not isinstance(reset_wk_raw, str)
                ):
                    continue
                try:
                    norm_polled = format_utc(parse_utc(polled_raw))
                    norm_reset = format_utc(parse_utc(reset_wk_raw))
                except InvalidInputError:
                    corrupt += 1
                    continue

                rows.append((line_no, event_id, norm_polled, provider, status, used_wk_bps, norm_reset))
    except OSError as exc:
        raise StorageError(f"Failed reading quota snapshots log {path}: {exc}") from exc
    return rows, corrupt


_WorktreeRow = tuple[
    int,
    str,
    str,
    str,
    bool,
    bool,
    bool,
    bool,
    int,
    float | None,
]


def _read_validated_worktree_events(path: Path) -> tuple[list[_WorktreeRow], int]:
    """Return validated wt.create / wt.teardown event rows and corrupt record count."""
    if not path.is_file():
        return [], 0
    rows: list[_WorktreeRow] = []
    corrupt = 0
    try:
        with path.open("rb") as fh:
            for line_no, raw_line in enumerate(fh, start=1):
                stripped = raw_line.strip()
                if not stripped:
                    continue
                try:
                    obj = json.loads(stripped.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    corrupt += 1
                    continue
                if not isinstance(obj, dict):
                    corrupt += 1
                    continue
                event_id = obj.get("event_id")
                event_name = obj.get("event")
                recorded_raw = obj.get("recorded_at_utc")
                if not (
                    isinstance(event_id, str)
                    and event_id.strip()
                    and isinstance(event_name, str)
                    and event_name in {"wt.create", "wt.teardown"}
                    and isinstance(recorded_raw, str)
                ):
                    corrupt += 1
                    continue
                try:
                    norm_ts = format_utc(parse_utc(recorded_raw))
                except InvalidInputError:
                    corrupt += 1
                    continue
                cow_supported = obj.get("cow_supported") is True
                uv_remapped = obj.get("uv_cache_remapped") is True
                has_backup = isinstance(obj.get("backup_ref"), str) and bool(
                    str(obj.get("backup_ref")).strip()
                )
                branch_deleted = obj.get("branch_deleted") is True
                reaped_raw = obj.get("reaped_pids")
                reaped_cnt = len(reaped_raw) if isinstance(reaped_raw, list) else 0
                dur_ms = _opt_non_neg_float(obj.get("duration_ms"))
                rows.append(
                    (
                        line_no,
                        event_id,
                        norm_ts,
                        event_name,
                        cow_supported,
                        uv_remapped,
                        has_backup,
                        branch_deleted,
                        reaped_cnt,
                        dur_ms,
                    )
                )
    except OSError as exc:
        raise StorageError(f"Failed reading worktree telemetry log {path}: {exc}") from exc
    return rows, corrupt


_RunRow = tuple[
    int,
    str,
    str,
    str,
    int | None,
    bool | None,
    bool,
    float | None,
]


def _read_validated_run_events(path: Path) -> tuple[list[_RunRow], int]:
    """Return validated run.complete event rows and corrupt record count."""
    if not path.is_file():
        return [], 0
    rows: list[_RunRow] = []
    corrupt = 0
    try:
        with path.open("rb") as fh:
            for line_no, raw_line in enumerate(fh, start=1):
                stripped = raw_line.strip()
                if not stripped:
                    continue
                try:
                    obj = json.loads(stripped.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    corrupt += 1
                    continue
                if not isinstance(obj, dict):
                    corrupt += 1
                    continue
                event_id = obj.get("event_id")
                event_name = obj.get("event")
                recorded_raw = obj.get("recorded_at_utc")
                harness = obj.get("harness")
                if not (
                    isinstance(event_id, str)
                    and event_id.strip()
                    and event_name == "run.complete"
                    and isinstance(recorded_raw, str)
                    and isinstance(harness, str)
                    and harness.strip()
                ):
                    corrupt += 1
                    continue
                try:
                    norm_ts = format_utc(parse_utc(recorded_raw))
                except InvalidInputError:
                    corrupt += 1
                    continue
                raw_rc = obj.get("worker_exit_code")
                worker_rc = raw_rc if isinstance(raw_rc, int) and not isinstance(raw_rc, bool) else None
                raw_gp = obj.get("gate_passed")
                gate_passed = raw_gp if isinstance(raw_gp, bool) else None
                timed_out = obj.get("timed_out") is True
                dur_ms = _opt_non_neg_float(obj.get("duration_ms"))
                rows.append((line_no, event_id, norm_ts, harness, worker_rc, gate_passed, timed_out, dur_ms))
    except OSError as exc:
        raise StorageError(f"Failed reading run telemetry log {path}: {exc}") from exc
    return rows, corrupt


def generate_report(
    telemetry_dir: Path,
    *,
    since_utc: datetime | None = None,
    until_utc: datetime | None = None,
    provider: Provider | None = None,
    campaign_id: str | None = None,
    reserve_floor_bps: int = 1500,
) -> ReportResult:
    if since_utc is not None and until_utc is not None and since_utc >= until_utc:
        raise InvalidInputError("--since must be strictly before --until")

    # Lazy-import duckdb so non-report CLI commands pay zero DuckDB import cost.
    import duckdb

    attempts_rows, att_corrupt = _read_validated_attempts(telemetry_dir / "attempts.jsonl")
    snapshot_rows, snap_corrupt = _read_validated_snapshots(telemetry_dir / "quota_snapshots.jsonl")
    wt_rows, wt_corrupt = _read_validated_worktree_events(telemetry_dir / "worktrees.jsonl")
    run_rows, run_corrupt = _read_validated_run_events(telemetry_dir / "runs.jsonl")
    corrupt_records = att_corrupt + snap_corrupt + wt_corrupt + run_corrupt
    floor_used_bps = max(0, BPS_SCALE - reserve_floor_bps)

    conn: Any = None
    try:
        conn = duckdb.connect(database=":memory:")
        conn.execute("SET TimeZone = 'UTC'")
        conn.execute("SET threads = 2")
        conn.execute("SET memory_limit = '256MB'")

        conn.execute(
            """
            CREATE TEMP TABLE raw_attempts (
                line_no BIGINT,
                event_id VARCHAR,
                recorded_at_utc VARCHAR,
                campaign_id VARCHAR,
                task_id VARCHAR,
                attempt_id VARCHAR,
                provider VARCHAR,
                model VARCHAR,
                kind VARCHAR,
                outcome VARCHAR,
                input_tokens BIGINT,
                cached_input_tokens BIGINT,
                output_tokens BIGINT,
                reasoning_tokens BIGINT,
                total_tokens BIGINT,
                duration_sec DOUBLE,
                cost_usd DOUBLE
            )
            """
        )
        if attempts_rows:
            conn.executemany(
                "INSERT INTO raw_attempts VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                attempts_rows,
            )

        conn.execute(
            """
            CREATE TEMP TABLE raw_snapshots (
                line_no BIGINT,
                event_id VARCHAR,
                polled_at_utc VARCHAR,
                provider VARCHAR,
                status VARCHAR,
                used_wk_bps BIGINT,
                reset_wk_at VARCHAR
            )
            """
        )
        if snapshot_rows:
            conn.executemany(
                "INSERT INTO raw_snapshots VALUES (?, ?, ?, ?, ?, ?, ?)",
                snapshot_rows,
            )

        conn.execute(
            """
            CREATE TEMP TABLE raw_worktrees (
                line_no BIGINT,
                event_id VARCHAR,
                recorded_at_utc VARCHAR,
                event VARCHAR,
                cow_supported BOOLEAN,
                uv_cache_remapped BOOLEAN,
                has_backup BOOLEAN,
                branch_deleted BOOLEAN,
                reaped_cnt BIGINT,
                duration_ms DOUBLE
            )
            """
        )
        if wt_rows:
            conn.executemany(
                "INSERT INTO raw_worktrees VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                wt_rows,
            )

        conn.execute(
            """
            CREATE TEMP TABLE raw_runs (
                line_no BIGINT,
                event_id VARCHAR,
                recorded_at_utc VARCHAR,
                harness VARCHAR,
                worker_exit_code BIGINT,
                gate_passed BOOLEAN,
                timed_out BOOLEAN,
                duration_ms DOUBLE
            )
            """
        )
        if run_rows:
            conn.executemany(
                "INSERT INTO raw_runs VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                run_rows,
            )

        since_str = format_utc(since_utc) if since_utc is not None else None
        until_str = format_utc(until_utc) if until_utc is not None else None
        prov_str = provider.value if provider is not None else None

        # Deduplicate validated attempts by event_id ordered by parsed TIMESTAMPTZ + line_no.
        conn.execute(
            """
            CREATE TEMP TABLE all_dedup_attempts AS
            WITH ranked AS (
                SELECT
                    line_no,
                    event_id,
                    CAST(recorded_at_utc AS TIMESTAMPTZ) AS ts,
                    campaign_id,
                    task_id,
                    attempt_id,
                    provider,
                    model,
                    kind,
                    outcome,
                    input_tokens,
                    cached_input_tokens,
                    output_tokens,
                    reasoning_tokens,
                    total_tokens,
                    duration_sec,
                    cost_usd,
                    ROW_NUMBER() OVER (
                        PARTITION BY event_id
                        ORDER BY CAST(recorded_at_utc AS TIMESTAMPTZ) ASC, line_no ASC
                    ) AS rn
                FROM raw_attempts
            )
            SELECT
                line_no, event_id, ts, campaign_id, task_id, attempt_id,
                provider, model, kind, outcome,
                input_tokens, cached_input_tokens, output_tokens, reasoning_tokens,
                total_tokens, duration_sec, cost_usd
            FROM ranked
            WHERE rn = 1
              AND (? IS NULL OR ts < CAST(? AS TIMESTAMPTZ))
              AND (? IS NULL OR provider = ?)
              AND (? IS NULL OR campaign_id = ?)
            """,
            [until_str, until_str, prov_str, prov_str, campaign_id, campaign_id],
        )

        # Select tasks that have at least one attempt in [since, until), then evaluate
        # their complete attempt history through `until` so --since never rewrites
        # first-pass history or erases prior correction cycles.
        conn.execute(
            """
            CREATE TEMP TABLE window_tasks AS
            SELECT DISTINCT provider, model, kind, campaign_id, task_id
            FROM all_dedup_attempts
            WHERE (? IS NULL OR ts >= CAST(? AS TIMESTAMPTZ))
            """,
            [since_str, since_str],
        )

        conn.execute(
            """
            CREATE TEMP TABLE scoped_attempts AS
            SELECT a.*
            FROM all_dedup_attempts a
            INNER JOIN window_tasks wt
              ON a.provider = wt.provider
             AND a.model = wt.model
             AND a.kind = wt.kind
             AND a.campaign_id = wt.campaign_id
             AND a.task_id = wt.task_id
            """
        )

        # Slice metrics per (provider, model, kind), separating STALL_RETRY from
        # TEST_FAILURE / REVIEW_REJECTION and excluding stall-only tasks from the
        # first_pass_acceptance_rate denominator.
        slice_rows = conn.execute(
            """
            WITH task_slice AS (
                SELECT
                    provider,
                    model,
                    kind,
                    campaign_id,
                    task_id,
                    MAX(CASE WHEN outcome = 'ACCEPTED' THEN 1 ELSE 0 END) AS is_accepted,
                    SUM(CASE WHEN outcome IN ('TEST_FAILURE', 'REVIEW_REJECTION') THEN 1 ELSE 0 END)
                        AS correction_cycles,
                    SUM(CASE WHEN outcome = 'STALL_RETRY' THEN 1 ELSE 0 END) AS stall_retries,
                    FIRST(outcome ORDER BY ts ASC, attempt_id ASC, line_no ASC)
                        FILTER (WHERE outcome <> 'STALL_RETRY') AS first_non_stall_outcome
                FROM scoped_attempts
                GROUP BY provider, model, kind, campaign_id, task_id
            )
            SELECT
                provider,
                model,
                kind,
                COUNT(*) AS total_tasks,
                SUM(is_accepted) AS accepted_tasks,
                AVG(CASE WHEN first_non_stall_outcome = 'ACCEPTED' THEN 1.0 ELSE 0.0 END)
                    FILTER (WHERE first_non_stall_outcome IS NOT NULL) AS first_pass_rate,
                AVG(CAST(correction_cycles AS DOUBLE)) AS avg_corrections,
                AVG(CAST(stall_retries AS DOUBLE)) AS avg_stalls
            FROM task_slice
            GROUP BY provider, model, kind
            ORDER BY provider ASC, model ASC, kind ASC
            """
        ).fetchall()

        outcome_rows = conn.execute(
            """
            SELECT provider, model, kind, outcome, COUNT(*) AS cnt
            FROM scoped_attempts
            GROUP BY provider, model, kind, outcome
            ORDER BY provider, model, kind, outcome
            """
        ).fetchall()

        outcomes_map: dict[tuple[str, str, str], dict[str, int]] = {}
        for p_val, m_val, k_val, out_val, cnt_val in outcome_rows:
            outcomes_map.setdefault((str(p_val), str(m_val), str(k_val)), {})[str(out_val)] = int(cnt_val)

        usage_rows = conn.execute(
            """
            SELECT
                provider,
                model,
                kind,
                COUNT(*) FILTER (WHERE total_tokens IS NOT NULL OR input_tokens IS NOT NULL)
                    AS measured_attempts,
                COALESCE(SUM(input_tokens), 0) AS sum_input,
                COALESCE(SUM(cached_input_tokens), 0) AS sum_cached,
                COALESCE(SUM(output_tokens), 0) AS sum_output,
                COALESCE(SUM(reasoning_tokens), 0) AS sum_reasoning,
                COALESCE(SUM(total_tokens), 0) AS sum_total,
                SUM(cost_usd) AS sum_cost,
                AVG(duration_sec) AS avg_dur
            FROM scoped_attempts
            GROUP BY provider, model, kind
            """
        ).fetchall()

        usage_map: dict[
            tuple[str, str, str],
            tuple[int, int, int, int, int, int, float | None, float | None],
        ] = {}
        grand_total_tokens = 0
        grand_cost_sum = 0.0
        has_any_cost = False
        for u_row in usage_rows:
            key = (str(u_row[0]), str(u_row[1]), str(u_row[2]))
            u_total = int(u_row[8])
            u_cost = round(float(u_row[9]), 6) if u_row[9] is not None else None
            u_dur = round(float(u_row[10]), 3) if u_row[10] is not None else None
            grand_total_tokens += u_total
            if u_cost is not None:
                grand_cost_sum += u_cost
                has_any_cost = True
            usage_map[key] = (
                int(u_row[3]),
                int(u_row[4]),
                int(u_row[5]),
                int(u_row[6]),
                int(u_row[7]),
                u_total,
                u_cost,
                u_dur,
            )

        by_slice_list: list[SliceMetrics] = []
        for row in slice_rows:
            s_key = (str(row[0]), str(row[1]), str(row[2]))
            accepted = int(row[4])
            m_att, s_in, s_cached, s_out, s_reason, s_total, s_cost, s_dur = usage_map.get(
                s_key, (0, 0, 0, 0, 0, 0, None, None)
            )
            tok_per_acc = round(s_total / float(accepted), 1) if (accepted > 0 and s_total > 0) else None
            cache_rate = round(s_cached / float(s_in), 4) if s_in > 0 else None
            tok_share = round(s_total / float(grand_total_tokens), 4) if grand_total_tokens > 0 else None
            by_slice_list.append(
                SliceMetrics(
                    provider=s_key[0],
                    model=s_key[1],
                    kind=s_key[2],
                    total_tasks=int(row[3]),
                    accepted_tasks=accepted,
                    first_pass_acceptance_rate=round(float(row[5]), 4) if row[5] is not None else None,
                    avg_correction_cycles=round(float(row[6]), 4),
                    avg_stall_retries=round(float(row[7]), 4),
                    outcome_counts=outcomes_map.get(s_key, {}),
                    measured_attempts=m_att,
                    input_tokens=s_in,
                    cached_input_tokens=s_cached,
                    output_tokens=s_out,
                    reasoning_tokens=s_reason,
                    total_tokens=s_total,
                    tokens_per_accepted_task=tok_per_acc,
                    cache_hit_rate=cache_rate,
                    share_of_total_tokens=tok_share,
                    total_cost_usd=s_cost,
                    avg_duration_sec=s_dur,
                )
            )
        by_slice = tuple(by_slice_list)

        # Weekly burn grouped by normalized provider reset instant (UTC fixed 168-hour interval).
        burn_rows = conn.execute(
            """
            WITH dedup_snaps AS (
                SELECT
                    line_no,
                    event_id,
                    CAST(polled_at_utc AS TIMESTAMPTZ) AS ts,
                    provider,
                    used_wk_bps,
                    CAST(reset_wk_at AS TIMESTAMPTZ) AS reset_ts,
                    reset_wk_at,
                    ROW_NUMBER() OVER (
                        PARTITION BY event_id
                        ORDER BY CAST(polled_at_utc AS TIMESTAMPTZ) ASC, line_no ASC
                    ) AS rn
                FROM raw_snapshots
            ),
            filtered_snaps AS (
                SELECT ts, provider, used_wk_bps, reset_ts, reset_wk_at
                FROM dedup_snaps
                WHERE rn = 1
                  AND (? IS NULL OR ts >= CAST(? AS TIMESTAMPTZ))
                  AND (? IS NULL OR ts < CAST(? AS TIMESTAMPTZ))
                  AND (? IS NULL OR provider = ?)
            ),
            snap_agg AS (
                SELECT
                    provider,
                    reset_ts,
                    MAX(used_wk_bps) AS peak_bps,
                    MIN(used_wk_bps) AS min_bps,
                    COUNT(*) AS snap_cnt,
                    MIN(ts) FILTER (WHERE used_wk_bps >= ?) AS floor_hit_ts
                FROM filtered_snaps
                GROUP BY provider, reset_ts
            )
            SELECT
                s.provider,
                s.reset_ts,
                s.peak_bps,
                s.min_bps,
                s.snap_cnt,
                s.floor_hit_ts,
                (
                    SELECT COUNT(DISTINCT (a.campaign_id, a.task_id))
                    FROM all_dedup_attempts a
                    WHERE a.provider = s.provider
                      AND a.outcome = 'ACCEPTED'
                      AND (? IS NULL OR a.ts >= CAST(? AS TIMESTAMPTZ))
                      AND a.ts >= (s.reset_ts - INTERVAL 168 HOUR)
                      AND a.ts < s.reset_ts
                ) AS accepted_tasks
            FROM snap_agg s
            ORDER BY s.provider ASC, s.reset_ts ASC
            """,
            [
                since_str,
                since_str,
                until_str,
                until_str,
                prov_str,
                prov_str,
                floor_used_bps,
                since_str,
                since_str,
            ],
        ).fetchall()

        weekly_burn: list[WeeklyBurnMetrics] = []
        for row in burn_rows:
            prov_name = str(row[0])
            reset_dt: datetime = row[1]
            reset_wk_str = format_utc(reset_dt.astimezone(UTC))
            peak_bps = int(row[2])
            min_bps = int(row[3])
            snap_cnt = int(row[4])
            floor_hit_dt: datetime | None = row[5]
            accepted_cnt = int(row[6])

            peak_pct = round(peak_bps / float(BPS_SCALE), 4)
            observed_burn_pct: float | None = None
            if snap_cnt >= 2:
                observed_burn_pct = round(max(0, peak_bps - min_bps) / float(BPS_SCALE), 4)

            hit_at_str: str | None = None
            hit_day: str | None = None
            if floor_hit_dt is not None:
                hit_utc = floor_hit_dt.astimezone(UTC)
                hit_at_str = format_utc(hit_utc)
                hit_day = _WEEKDAYS[hit_utc.weekday()]

            wk_per_task = (
                round(observed_burn_pct / accepted_cnt, 4)
                if (observed_burn_pct is not None and accepted_cnt > 0)
                else None
            )
            weekly_burn.append(
                WeeklyBurnMetrics(
                    provider=prov_name,
                    reset_wk_at=reset_wk_str,
                    peak_used_wk_bps=peak_bps,
                    peak_used_wk_pct=peak_pct,
                    observed_burn_wk_pct=observed_burn_pct,
                    reserve_floor_used_bps=floor_used_bps,
                    reserve_floor_hit_at_utc=hit_at_str,
                    reserve_floor_hit_day=hit_day,
                    accepted_tasks=accepted_cnt,
                    wk_pct_per_accepted_task=wk_per_task,
                )
            )

        wt_agg = conn.execute(
            """
            WITH dedup_wt AS (
                SELECT
                    line_no,
                    event_id,
                    CAST(recorded_at_utc AS TIMESTAMPTZ) AS ts,
                    event,
                    cow_supported,
                    uv_cache_remapped,
                    has_backup,
                    branch_deleted,
                    reaped_cnt,
                    duration_ms,
                    ROW_NUMBER() OVER (
                        PARTITION BY event_id
                        ORDER BY CAST(recorded_at_utc AS TIMESTAMPTZ) ASC, line_no ASC
                    ) AS rn
                FROM raw_worktrees
            ),
            filtered_wt AS (
                SELECT *
                FROM dedup_wt
                WHERE rn = 1
                  AND (? IS NULL OR ts >= CAST(? AS TIMESTAMPTZ))
                  AND (? IS NULL OR ts < CAST(? AS TIMESTAMPTZ))
            )
            SELECT
                COUNT(*) FILTER (WHERE event = 'wt.create') AS creates,
                COUNT(*) FILTER (WHERE event = 'wt.teardown') AS teardowns,
                COUNT(*) FILTER (WHERE event = 'wt.create' AND cow_supported) AS cow_creates,
                COUNT(*) FILTER (WHERE event = 'wt.create' AND uv_cache_remapped) AS uv_remaps,
                COUNT(*) FILTER (WHERE event = 'wt.teardown' AND has_backup) AS backups,
                COUNT(*) FILTER (WHERE event = 'wt.teardown' AND branch_deleted) AS branch_deletes,
                COALESCE(SUM(reaped_cnt) FILTER (WHERE event = 'wt.teardown'), 0) AS reaped_total,
                AVG(duration_ms) FILTER (WHERE event = 'wt.create') AS avg_create_ms,
                AVG(duration_ms) FILTER (WHERE event = 'wt.teardown') AS avg_teardown_ms
            FROM filtered_wt
            """,
            [since_str, since_str, until_str, until_str],
        ).fetchone()
        wt_summary = WorktreeReportSummary(
            creates=int(wt_agg[0]) if wt_agg is not None else 0,
            teardowns=int(wt_agg[1]) if wt_agg is not None else 0,
            cow_supported_creates=int(wt_agg[2]) if wt_agg is not None else 0,
            uv_cache_remapped_creates=int(wt_agg[3]) if wt_agg is not None else 0,
            backups_created=int(wt_agg[4]) if wt_agg is not None else 0,
            branches_deleted=int(wt_agg[5]) if wt_agg is not None else 0,
            reaped_pids_total=int(wt_agg[6]) if wt_agg is not None else 0,
            avg_create_ms=round(float(wt_agg[7]), 2)
            if wt_agg is not None and wt_agg[7] is not None
            else None,
            avg_teardown_ms=(
                round(float(wt_agg[8]), 2) if wt_agg is not None and wt_agg[8] is not None else None
            ),
        )

        run_agg = conn.execute(
            """
            WITH dedup_runs AS (
                SELECT
                    line_no,
                    event_id,
                    CAST(recorded_at_utc AS TIMESTAMPTZ) AS ts,
                    harness,
                    worker_exit_code,
                    gate_passed,
                    timed_out,
                    duration_ms,
                    ROW_NUMBER() OVER (
                        PARTITION BY event_id
                        ORDER BY CAST(recorded_at_utc AS TIMESTAMPTZ) ASC, line_no ASC
                    ) AS rn
                FROM raw_runs
            ),
            filtered_runs AS (
                SELECT *
                FROM dedup_runs
                WHERE rn = 1
                  AND (? IS NULL OR ts >= CAST(? AS TIMESTAMPTZ))
                  AND (? IS NULL OR ts < CAST(? AS TIMESTAMPTZ))
            )
            SELECT
                COUNT(*) AS total_runs,
                COUNT(*) FILTER (WHERE worker_exit_code = 0 AND NOT timed_out) AS worker_ok,
                COUNT(*) FILTER (WHERE gate_passed IS TRUE) AS gate_passed,
                COUNT(*) FILTER (WHERE gate_passed IS FALSE) AS gate_failed,
                COUNT(*) FILTER (WHERE timed_out) AS timed_out,
                AVG(duration_ms) AS avg_duration_ms
            FROM filtered_runs
            """,
            [since_str, since_str, until_str, until_str],
        ).fetchone()
        harness_rows = conn.execute(
            """
            WITH dedup_runs AS (
                SELECT
                    line_no,
                    event_id,
                    CAST(recorded_at_utc AS TIMESTAMPTZ) AS ts,
                    harness,
                    ROW_NUMBER() OVER (
                        PARTITION BY event_id
                        ORDER BY CAST(recorded_at_utc AS TIMESTAMPTZ) ASC, line_no ASC
                    ) AS rn
                FROM raw_runs
            )
            SELECT harness, COUNT(*) AS cnt
            FROM dedup_runs
            WHERE rn = 1
              AND (? IS NULL OR ts >= CAST(? AS TIMESTAMPTZ))
              AND (? IS NULL OR ts < CAST(? AS TIMESTAMPTZ))
            GROUP BY harness
            ORDER BY harness ASC
            """,
            [since_str, since_str, until_str, until_str],
        ).fetchall()
        run_summary = RunReportSummary(
            total_runs=int(run_agg[0]) if run_agg is not None else 0,
            worker_ok=int(run_agg[1]) if run_agg is not None else 0,
            gate_passed=int(run_agg[2]) if run_agg is not None else 0,
            gate_failed=int(run_agg[3]) if run_agg is not None else 0,
            timed_out=int(run_agg[4]) if run_agg is not None else 0,
            avg_duration_ms=(
                round(float(run_agg[5]), 2) if run_agg is not None and run_agg[5] is not None else None
            ),
            by_harness={str(r[0]): int(r[1]) for r in harness_rows},
        )

        return ReportResult(
            since_utc=since_utc,
            until_utc=until_utc,
            provider_filter=provider.value if provider is not None else "all",
            campaign_filter=campaign_id,
            corrupt_records=corrupt_records,
            reserve_floor_bps=reserve_floor_bps,
            by_slice=by_slice,
            weekly_burn=tuple(weekly_burn),
            total_tokens=grand_total_tokens,
            total_cost_usd=round(grand_cost_sum, 6) if has_any_cost else None,
            worktrees=wt_summary,
            runs=run_summary,
        )
    except Exception as exc:
        if isinstance(exc, (InvalidInputError, StorageError)):
            raise
        raise StorageError(f"DuckDB report query failed: {exc}") from exc
    finally:
        if conn is not None:
            conn.close()
