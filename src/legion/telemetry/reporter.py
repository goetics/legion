"""Lazy-loaded DuckDB analytics reporter over Legion JSONL telemetry logs."""

from __future__ import annotations

import json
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
class ReportResult:
    since_utc: datetime | None
    until_utc: datetime | None
    provider_filter: str
    campaign_filter: str | None
    corrupt_records: int
    reserve_floor_bps: int
    by_slice: tuple[SliceMetrics, ...]
    weekly_burn: tuple[WeeklyBurnMetrics, ...]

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
            "by_slice": [s.to_dict() for s in self.by_slice],
            "weekly_burn": [w.to_dict() for w in self.weekly_burn],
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


def _read_validated_attempts(
    path: Path,
) -> tuple[list[tuple[int, str, str, str, str, str, str, str, str, str]], int]:
    if not path.is_file():
        return [], 0
    rows: list[tuple[int, str, str, str, str, str, str, str, str, str]] = []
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
    corrupt_records = att_corrupt + snap_corrupt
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
                outcome VARCHAR
            )
            """
        )
        if attempts_rows:
            conn.executemany(
                "INSERT INTO raw_attempts VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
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
                    ROW_NUMBER() OVER (
                        PARTITION BY event_id
                        ORDER BY CAST(recorded_at_utc AS TIMESTAMPTZ) ASC, line_no ASC
                    ) AS rn
                FROM raw_attempts
            )
            SELECT
                line_no, event_id, ts, campaign_id, task_id, attempt_id,
                provider, model, kind, outcome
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

        by_slice = tuple(
            SliceMetrics(
                provider=str(row[0]),
                model=str(row[1]),
                kind=str(row[2]),
                total_tasks=int(row[3]),
                accepted_tasks=int(row[4]),
                first_pass_acceptance_rate=round(float(row[5]), 4) if row[5] is not None else None,
                avg_correction_cycles=round(float(row[6]), 4),
                avg_stall_retries=round(float(row[7]), 4),
                outcome_counts=outcomes_map.get((str(row[0]), str(row[1]), str(row[2])), {}),
            )
            for row in slice_rows
        )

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

        return ReportResult(
            since_utc=since_utc,
            until_utc=until_utc,
            provider_filter=provider.value if provider is not None else "all",
            campaign_filter=campaign_id,
            corrupt_records=corrupt_records,
            reserve_floor_bps=reserve_floor_bps,
            by_slice=by_slice,
            weekly_burn=tuple(weekly_burn),
        )
    except Exception as exc:
        if isinstance(exc, (InvalidInputError, StorageError)):
            raise
        raise StorageError(f"DuckDB report query failed: {exc}") from exc
    finally:
        if conn is not None:
            conn.close()
