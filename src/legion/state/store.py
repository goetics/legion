"""SQLite WAL coordination store for monotonic quota snapshots, circuit breaker, and leases."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from legion.config import LegionConfig
from legion.domain.errors import ExecPolicyError, InvalidInputError, StorageError
from legion.domain.models import (
    CandidateEvaluation,
    Clock,
    DispatchRecord,
    DispatchState,
    LeaseRecord,
    LeaseState,
    ModelResolution,
    Provider,
    ProviderQuotaSnapshot,
    QuotaProvider,
    QuotaStatus,
    RouteRequest,
    TaskKind,
    format_utc,
    parse_utc,
)
from legion.routing.constraints import InflightLoad
from legion.routing.scoring import evaluate_and_select

MAX_LEASE_TTL_SEC = 7 * 86_400  # 7 days upper bound prevents timedelta OverflowError


def compute_request_fingerprint(
    request: RouteRequest,
    *,
    est_tokens: int,
    req_5h_bps: int,
    req_wk_bps: int,
) -> str:
    canonical = json.dumps(
        {
            "kind": request.kind.value,
            "sensitivity": request.sensitivity.value,
            "assurance_tier": request.assurance_tier.value,
            "profile": request.profile,
            "profile_fingerprint": request.profile_fingerprint,
            "author_model": request.author_model,
            "requires_shell": request.requires_shell,
            "egress_scope": sorted(request.egress_scope),
            "author_provider": request.author_provider.value if request.author_provider else None,
            "est_tokens": est_tokens,
            "req_5h_bps": req_5h_bps,
            "req_wk_bps": req_wk_bps,
            "allow_prime": request.allow_prime,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS provider_state (
    provider TEXT PRIMARY KEY,
    last_attempt_started_at_utc TEXT,
    poll_started_at_utc TEXT,
    polled_at_utc TEXT,
    used_5h_bps INTEGER,
    reset_5h_at_utc TEXT,
    used_wk_bps INTEGER,
    reset_wk_at_utc TEXT,
    consecutive_failures INTEGER NOT NULL DEFAULT 0,
    circuit_open_until_utc TEXT,
    last_error TEXT,
    plan_type TEXT
);

CREATE TABLE IF NOT EXISTS leases (
    lease_id TEXT PRIMARY KEY,
    campaign_id TEXT NOT NULL,
    task_id TEXT NOT NULL,
    attempt_id TEXT NOT NULL,
    provider TEXT NOT NULL,
    est_5h_bps INTEGER NOT NULL,
    est_wk_bps INTEGER NOT NULL,
    state TEXT NOT NULL,
    created_at_utc TEXT NOT NULL,
    expires_at_utc TEXT NOT NULL,
    completed_at_utc TEXT,
    released_at_utc TEXT,
    cancel_reason TEXT,
    request_fingerprint TEXT NOT NULL DEFAULT '',
    worktree_path TEXT,
    worktree_branch TEXT,
    worktree_state TEXT,
    UNIQUE(campaign_id, task_id, attempt_id)
);

CREATE INDEX IF NOT EXISTS idx_leases_provider_state ON leases(provider, state);

CREATE TABLE IF NOT EXISTS dispatches (
    dispatch_id TEXT PRIMARY KEY,
    lease_id TEXT UNIQUE,
    campaign_id TEXT NOT NULL,
    task_id TEXT NOT NULL,
    attempt_id TEXT NOT NULL,
    kind TEXT NOT NULL,
    provider TEXT NOT NULL,
    model TEXT NOT NULL,
    harness_alias TEXT NOT NULL,
    role TEXT NOT NULL,
    effort TEXT NOT NULL,
    state TEXT NOT NULL,
    created_at_utc TEXT NOT NULL,
    started_at_utc TEXT,
    finished_at_utc TEXT,
    exit_code INTEGER,
    duration_sec REAL,
    cmd_basename TEXT,
    sensitivity TEXT, assurance_tier TEXT, profile TEXT, profile_fingerprint TEXT,
    author_model TEXT, author_provider TEXT, requires_shell INTEGER,
    egress_scope TEXT, egress_auth_id TEXT, heartbeat_at_utc TEXT,
    request_fingerprint TEXT NOT NULL DEFAULT '',
    input_tokens INTEGER,
    cached_input_tokens INTEGER,
    output_tokens INTEGER,
    reasoning_tokens INTEGER,
    total_tokens INTEGER,
    cost_usd REAL,
    UNIQUE(campaign_id, task_id, attempt_id)
);

CREATE INDEX IF NOT EXISTS idx_dispatches_lease_id ON dispatches(lease_id);

CREATE TABLE IF NOT EXISTS provider_cooldowns (
    provider TEXT NOT NULL,
    model TEXT NOT NULL,
    cooldown_until_utc TEXT NOT NULL,
    reason TEXT NOT NULL,
    hit_count INTEGER NOT NULL DEFAULT 1,
    PRIMARY KEY (provider, model)
);

CREATE TABLE IF NOT EXISTS campaigns (
    campaign_id TEXT PRIMARY KEY,
    sensitivity TEXT NOT NULL,
    created_at_utc TEXT NOT NULL,
    updated_at_utc TEXT NOT NULL,
    last_auth_id TEXT
);

CREATE TABLE IF NOT EXISTS runner_runs (
    run_id TEXT PRIMARY KEY,
    stamp TEXT NOT NULL,
    lease_id TEXT,
    harness TEXT NOT NULL,
    model TEXT,
    wt_dir TEXT NOT NULL,
    log_path TEXT NOT NULL,
    worker_exit_code INTEGER,
    gate_passed INTEGER,
    gate_exit_code INTEGER,
    timed_out INTEGER NOT NULL DEFAULT 0,
    duration_ms REAL NOT NULL,
    recorded_at_utc TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_runner_runs_lease_id ON runner_runs(lease_id);
"""

_SENSITIVITY_RANK: dict[str, int] = {"nonsensitive": 0, "in_house": 1, "local_only": 2}


def stricter_sensitivity(*values: str | None) -> str | None:
    """Return the most restrictive sensitivity tier among the provided values."""
    known = [v for v in values if v is not None]
    if not known:
        return None
    return max(known, key=lambda v: _SENSITIVITY_RANK.get(v, 2))


@dataclass(frozen=True)
class ProviderCacheView:
    snapshot: ProviderQuotaSnapshot | None
    is_fresh: bool
    circuit_open: bool


def _is_circuit_open(row: sqlite3.Row, now_utc: datetime) -> bool:
    circuit_until_raw = row["circuit_open_until_utc"]
    if circuit_until_raw is None:
        return False
    return now_utc < parse_utc(circuit_until_raw)


def _row_to_snapshot(
    row: sqlite3.Row,
    *,
    now_utc: datetime,
    cache_ttl_sec: int,
    max_stale_sec: int,
    circuit_open: bool,
) -> tuple[ProviderQuotaSnapshot, bool]:
    provider = QuotaProvider(row["provider"])
    poll_started = parse_utc(row["poll_started_at_utc"]) if row["poll_started_at_utc"] else None
    polled_at = parse_utc(row["polled_at_utc"]) if row["polled_at_utc"] else None
    reset_5h = parse_utc(row["reset_5h_at_utc"]) if row["reset_5h_at_utc"] else None
    reset_wk = parse_utc(row["reset_wk_at_utc"]) if row["reset_wk_at_utc"] else None
    used_5h = int(row["used_5h_bps"]) if row["used_5h_bps"] is not None else None
    used_wk = int(row["used_wk_bps"]) if row["used_wk_bps"] is not None else None
    failures = int(row["consecutive_failures"])
    last_error = str(row["last_error"]) if row["last_error"] is not None else None
    plan_type = str(row["plan_type"]) if row["plan_type"] is not None else None

    if polled_at is None or used_wk is None:
        return (
            ProviderQuotaSnapshot(
                provider=provider,
                status=QuotaStatus.UNAVAILABLE,
                poll_started_at_utc=poll_started,
                polled_at_utc=polled_at,
                used_5h_bps=used_5h,
                reset_5h_at_utc=reset_5h,
                used_wk_bps=used_wk,
                reset_wk_at_utc=reset_wk,
                consecutive_failures=failures,
                stale=True,
                source_age_sec=None,
                error=last_error,
                plan_type=plan_type,
            ),
            False,
        )

    age_sec = max(0.0, (now_utc - polled_at).total_seconds())
    is_fresh = age_sec <= cache_ttl_sec and failures == 0 and not circuit_open
    if is_fresh:
        status = QuotaStatus.CACHED
        stale = False
    elif age_sec <= max_stale_sec:
        status = QuotaStatus.DEGRADED if (failures > 0 or circuit_open) else QuotaStatus.CACHED
        stale = age_sec > cache_ttl_sec
    else:
        status = QuotaStatus.UNAVAILABLE
        stale = True

    return (
        ProviderQuotaSnapshot(
            provider=provider,
            status=status,
            poll_started_at_utc=poll_started,
            polled_at_utc=polled_at,
            used_5h_bps=used_5h,
            reset_5h_at_utc=reset_5h,
            used_wk_bps=used_wk,
            reset_wk_at_utc=reset_wk,
            consecutive_failures=failures,
            stale=stale,
            source_age_sec=age_sec,
            error=last_error,
            plan_type=plan_type,
        ),
        is_fresh,
    )


def _insert_dispatch(
    conn: sqlite3.Connection,
    dispatch_id: str,
    lease_id: str | None,
    request: RouteRequest,
    resolution: ModelResolution,
    now_str: str,
    fingerprint: str,
) -> None:
    conn.execute(
        """
        INSERT INTO dispatches (
            dispatch_id, lease_id, campaign_id, task_id, attempt_id,
            kind, provider, model, harness_alias, role, effort,
            state, created_at_utc, request_fingerprint,
            sensitivity, assurance_tier, profile, profile_fingerprint,
            author_model, author_provider, requires_shell, egress_scope
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            dispatch_id,
            lease_id,
            request.campaign_id,
            request.task_id,
            request.attempt_id,
            request.kind.value,
            resolution.provider.value,
            resolution.model,
            resolution.harness_alias,
            resolution.role,
            resolution.effort,
            DispatchState.PENDING.value,
            now_str,
            fingerprint,
            request.sensitivity.value,
            request.assurance_tier.value,
            request.profile,
            request.profile_fingerprint,
            request.author_model,
            request.author_provider.value if request.author_provider else None,
            request.requires_shell,
            json.dumps(sorted(request.egress_scope)) if request.egress_scope else None,
        ),
    )


class CoordStore:
    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path
        try:
            self._db_path.parent.mkdir(parents=True, exist_ok=True)
            with self._connect() as conn:
                conn.executescript(_SCHEMA_SQL)
            with self._write_tx() as conn:
                cols = {r["name"] for r in conn.execute("PRAGMA table_info(leases)").fetchall()}
                if "request_fingerprint" not in cols:
                    conn.execute("ALTER TABLE leases ADD COLUMN request_fingerprint TEXT NOT NULL DEFAULT ''")
                for col_name, col_type in (
                    ("worktree_path", "TEXT"),
                    ("worktree_branch", "TEXT"),
                    ("worktree_state", "TEXT"),
                ):
                    if col_name not in cols:
                        conn.execute(f"ALTER TABLE leases ADD COLUMN {col_name} {col_type}")
                disp_cols = {r["name"] for r in conn.execute("PRAGMA table_info(dispatches)").fetchall()}
                for col_name, col_type in (
                    ("sensitivity", "TEXT"),
                    ("assurance_tier", "TEXT"),
                    ("profile", "TEXT"),
                    ("profile_fingerprint", "TEXT"),
                    ("author_model", "TEXT"),
                    ("author_provider", "TEXT"),
                    ("requires_shell", "INTEGER"),
                    ("egress_scope", "TEXT"),
                    ("egress_auth_id", "TEXT"),
                    ("heartbeat_at_utc", "TEXT"),
                    ("input_tokens", "INTEGER"),
                    ("cached_input_tokens", "INTEGER"),
                    ("output_tokens", "INTEGER"),
                    ("reasoning_tokens", "INTEGER"),
                    ("total_tokens", "INTEGER"),
                    ("cost_usd", "REAL"),
                ):
                    if col_name not in disp_cols:
                        conn.execute(f"ALTER TABLE dispatches ADD COLUMN {col_name} {col_type}")
        except (OSError, sqlite3.Error) as exc:
            raise StorageError(f"Failed initializing coordination database {db_path}: {exc}") from exc

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn: sqlite3.Connection | None = None
        try:
            conn = sqlite3.connect(self._db_path, timeout=5.0, isolation_level=None)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute("PRAGMA busy_timeout=5000")
            yield conn
        except sqlite3.Error as exc:
            raise StorageError(f"SQLite error on {self._db_path}: {exc}") from exc
        finally:
            if conn is not None:
                conn.close()

    @contextmanager
    def _write_tx(self, *, dry_run: bool = False) -> Iterator[sqlite3.Connection]:
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                yield conn
                conn.execute("ROLLBACK" if dry_run else "COMMIT")
            except BaseException:
                conn.execute("ROLLBACK")
                raise

    def get_provider_cache(
        self,
        provider: QuotaProvider,
        *,
        now_utc: datetime,
        cache_ttl_sec: int,
        max_stale_sec: int,
    ) -> ProviderCacheView:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM provider_state WHERE provider = ?",
                (provider.value,),
            ).fetchone()
        if row is None:
            return ProviderCacheView(snapshot=None, is_fresh=False, circuit_open=False)

        circuit_open = _is_circuit_open(row, now_utc)
        snapshot, is_fresh = _row_to_snapshot(
            row,
            now_utc=now_utc,
            cache_ttl_sec=cache_ttl_sec,
            max_stale_sec=max_stale_sec,
            circuit_open=circuit_open,
        )
        return ProviderCacheView(snapshot=snapshot, is_fresh=is_fresh, circuit_open=circuit_open)

    def record_poll_success(
        self,
        snapshot: ProviderQuotaSnapshot,
        *,
        accounting_lag_sec: int,
        cache_ttl_sec: int = 60,
        max_stale_sec: int = 900,
    ) -> tuple[ProviderQuotaSnapshot, int]:
        if snapshot.poll_started_at_utc is None or snapshot.polled_at_utc is None:
            raise StorageError("Fresh poll snapshot must include poll_started_at_utc and polled_at_utc")

        with self._write_tx() as conn:
            row = conn.execute(
                "SELECT * FROM provider_state WHERE provider = ?",
                (snapshot.provider.value,),
            ).fetchone()

            # Monotonic guard across ALL attempts (both successes and failures):
            # an older poll must never overwrite a newer snapshot or clear newer failures.
            if row is not None and row["last_attempt_started_at_utc"] is not None:
                latest_attempt = parse_utc(row["last_attempt_started_at_utc"])
                if snapshot.poll_started_at_utc < latest_attempt:
                    stored_snap, _ = _row_to_snapshot(
                        row,
                        now_utc=snapshot.polled_at_utc,
                        cache_ttl_sec=cache_ttl_sec,
                        max_stale_sec=max_stale_sec,
                        circuit_open=_is_circuit_open(row, snapshot.polled_at_utc),
                    )
                    return stored_snap, 0

            started_str = format_utc(snapshot.poll_started_at_utc)
            polled_str = format_utc(snapshot.polled_at_utc)
            conn.execute(
                """
                INSERT INTO provider_state (
                    provider, last_attempt_started_at_utc, poll_started_at_utc, polled_at_utc,
                    used_5h_bps, reset_5h_at_utc, used_wk_bps, reset_wk_at_utc,
                    consecutive_failures, circuit_open_until_utc, last_error, plan_type
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0, NULL, NULL, ?)
                ON CONFLICT(provider) DO UPDATE SET
                    last_attempt_started_at_utc = excluded.last_attempt_started_at_utc,
                    poll_started_at_utc = excluded.poll_started_at_utc,
                    polled_at_utc = excluded.polled_at_utc,
                    used_5h_bps = excluded.used_5h_bps,
                    reset_5h_at_utc = excluded.reset_5h_at_utc,
                    used_wk_bps = excluded.used_wk_bps,
                    reset_wk_at_utc = excluded.reset_wk_at_utc,
                    consecutive_failures = 0,
                    circuit_open_until_utc = NULL,
                    last_error = NULL,
                    plan_type = excluded.plan_type
                """,
                (
                    snapshot.provider.value,
                    started_str,
                    started_str,
                    polled_str,
                    snapshot.used_5h_bps,
                    format_utc(snapshot.reset_5h_at_utc) if snapshot.reset_5h_at_utc else None,
                    snapshot.used_wk_bps,
                    format_utc(snapshot.reset_wk_at_utc) if snapshot.reset_wk_at_utc else None,
                    snapshot.plan_type,
                ),
            )

            # Release pending_poll_release leases ONLY when poll was initiated after
            # completed_at_utc + accounting_lag_sec.
            cutoff = snapshot.poll_started_at_utc - timedelta(seconds=accounting_lag_sec)
            pending_rows = conn.execute(
                """
                SELECT lease_id, completed_at_utc
                FROM leases
                WHERE provider = ? AND state = ? AND completed_at_utc IS NOT NULL
                """,
                (snapshot.provider.value, LeaseState.PENDING_POLL_RELEASE.value),
            ).fetchall()

            released = 0
            for prow in pending_rows:
                completed_at = parse_utc(prow["completed_at_utc"])
                if completed_at <= cutoff:
                    conn.execute(
                        "UPDATE leases SET state = ?, released_at_utc = ? WHERE lease_id = ?",
                        (LeaseState.RELEASED.value, polled_str, prow["lease_id"]),
                    )
                    released += 1

        return snapshot, released

    def record_poll_failure(
        self,
        provider: QuotaProvider,
        *,
        poll_started_at_utc: datetime,
        now_utc: datetime,
        error_msg: str,
        failure_threshold: int,
        cooldown_sec: int,
        cache_ttl_sec: int = 60,
        max_stale_sec: int = 900,
    ) -> ProviderQuotaSnapshot:
        with self._write_tx() as conn:
            row = conn.execute(
                "SELECT * FROM provider_state WHERE provider = ?",
                (provider.value,),
            ).fetchone()

            # Monotonic guard: an older poll failing after a newer attempt must not
            # increment failure counts or trip the circuit breaker.
            if row is not None and row["last_attempt_started_at_utc"] is not None:
                latest_attempt = parse_utc(row["last_attempt_started_at_utc"])
                if poll_started_at_utc < latest_attempt:
                    snap, _ = _row_to_snapshot(
                        row,
                        now_utc=now_utc,
                        cache_ttl_sec=cache_ttl_sec,
                        max_stale_sec=max_stale_sec,
                        circuit_open=_is_circuit_open(row, now_utc),
                    )
                    return snap

            prev_failures = int(row["consecutive_failures"]) if row is not None else 0
            new_failures = prev_failures + 1
            circuit_open_until: str | None = None
            circuit_open = False
            if new_failures >= failure_threshold:
                circuit_open_until = format_utc(now_utc + timedelta(seconds=cooldown_sec))
                circuit_open = True

            started_str = format_utc(poll_started_at_utc)
            if row is None:
                conn.execute(
                    """
                    INSERT INTO provider_state (
                        provider, last_attempt_started_at_utc,
                        consecutive_failures, circuit_open_until_utc, last_error
                    ) VALUES (?, ?, ?, ?, ?)
                    """,
                    (provider.value, started_str, new_failures, circuit_open_until, error_msg),
                )
            else:
                conn.execute(
                    """
                    UPDATE provider_state
                    SET last_attempt_started_at_utc = ?,
                        consecutive_failures = ?,
                        circuit_open_until_utc = ?,
                        last_error = ?
                    WHERE provider = ?
                    """,
                    (started_str, new_failures, circuit_open_until, error_msg, provider.value),
                )

            updated = conn.execute(
                "SELECT * FROM provider_state WHERE provider = ?",
                (provider.value,),
            ).fetchone()
            if updated is None:
                raise StorageError(f"Missing provider_state row after failure update for {provider.value}")

        snap, _ = _row_to_snapshot(
            updated,
            now_utc=now_utc,
            cache_ttl_sec=0,
            max_stale_sec=max_stale_sec,
            circuit_open=circuit_open,
        )
        return snap

    def verify_lease_ownership(
        self,
        lease_id: str,
        *,
        campaign_id: str,
        task_id: str,
        attempt_id: str,
        provider: Provider,
    ) -> LeaseState | None:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT campaign_id, task_id, attempt_id, provider, state
                FROM leases
                WHERE lease_id = ?
                """,
                (lease_id,),
            ).fetchone()
        if row is None:
            return None
        if (
            row["campaign_id"] != campaign_id
            or row["task_id"] != task_id
            or row["attempt_id"] != attempt_id
            or row["provider"] != provider.value
        ):
            raise InvalidInputError(
                f"Lease {lease_id!r} ownership mismatch: belongs to "
                f"({row['campaign_id']}, {row['task_id']}, {row['attempt_id']}, {row['provider']})"
            )
        return LeaseState(row["state"])

    def mark_lease_pending_poll_release(
        self,
        lease_id: str,
        *,
        campaign_id: str,
        task_id: str,
        attempt_id: str,
        provider: Provider,
        completed_at_utc: datetime,
    ) -> LeaseState | None:
        with self._write_tx() as conn:
            self._expire_overdue_leases_tx(conn, completed_at_utc)
            row = conn.execute(
                """
                SELECT campaign_id, task_id, attempt_id, provider, state
                FROM leases
                WHERE lease_id = ?
                """,
                (lease_id,),
            ).fetchone()
            if row is None:
                return None
            if (
                row["campaign_id"] != campaign_id
                or row["task_id"] != task_id
                or row["attempt_id"] != attempt_id
                or row["provider"] != provider.value
            ):
                raise InvalidInputError(
                    f"Lease {lease_id!r} ownership mismatch: belongs to "
                    f"({row['campaign_id']}, {row['task_id']}, {row['attempt_id']}, {row['provider']})"
                )
            current = LeaseState(row["state"])
            if current is LeaseState.ACTIVE:
                conn.execute(
                    "UPDATE leases SET state = ?, completed_at_utc = ? WHERE lease_id = ?",
                    (LeaseState.PENDING_POLL_RELEASE.value, format_utc(completed_at_utc), lease_id),
                )
                return LeaseState.PENDING_POLL_RELEASE
            return current

    def _row_to_lease(self, row: sqlite3.Row) -> LeaseRecord:
        keys = set(row.keys())
        return LeaseRecord(
            lease_id=str(row["lease_id"]),
            campaign_id=str(row["campaign_id"]),
            task_id=str(row["task_id"]),
            attempt_id=str(row["attempt_id"]),
            provider=QuotaProvider(row["provider"]),
            est_5h_bps=int(row["est_5h_bps"]),
            est_wk_bps=int(row["est_wk_bps"]),
            state=LeaseState(row["state"]),
            created_at_utc=parse_utc(row["created_at_utc"]),
            expires_at_utc=parse_utc(row["expires_at_utc"]),
            completed_at_utc=parse_utc(row["completed_at_utc"]) if row["completed_at_utc"] else None,
            released_at_utc=parse_utc(row["released_at_utc"]) if row["released_at_utc"] else None,
            cancel_reason=str(row["cancel_reason"]) if row["cancel_reason"] is not None else None,
            worktree_path=(
                str(row["worktree_path"])
                if "worktree_path" in keys and row["worktree_path"] is not None
                else None
            ),
            worktree_branch=(
                str(row["worktree_branch"])
                if "worktree_branch" in keys and row["worktree_branch"] is not None
                else None
            ),
            worktree_state=(
                str(row["worktree_state"])
                if "worktree_state" in keys and row["worktree_state"] is not None
                else None
            ),
        )

    def bind_lease_worktree(
        self,
        lease_id: str,
        *,
        worktree_path: str,
        branch: str,
    ) -> LeaseRecord:
        with self._write_tx() as conn:
            row = conn.execute("SELECT * FROM leases WHERE lease_id = ?", (lease_id,)).fetchone()
            if row is None:
                raise InvalidInputError(f"Lease not found: {lease_id!r}")
            conn.execute(
                """
                UPDATE leases
                SET worktree_path = ?, worktree_branch = ?, worktree_state = ?
                WHERE lease_id = ?
                """,
                (worktree_path, branch, "bound", lease_id),
            )
            updated = conn.execute("SELECT * FROM leases WHERE lease_id = ?", (lease_id,)).fetchone()
            if updated is None:
                raise StorageError(f"Lease vanished during worktree bind: {lease_id!r}")
            return self._row_to_lease(updated)

    def mark_lease_worktree_torn_down(
        self,
        *,
        worktree_path: str | None = None,
        lease_id: str | None = None,
    ) -> LeaseRecord | None:
        if worktree_path is None and lease_id is None:
            return None
        with self._write_tx() as conn:
            if lease_id is not None:
                row = conn.execute("SELECT * FROM leases WHERE lease_id = ?", (lease_id,)).fetchone()
            else:
                row = conn.execute(
                    """
                    SELECT * FROM leases
                    WHERE worktree_path = ?
                    ORDER BY created_at_utc DESC
                    LIMIT 1
                    """,
                    (worktree_path,),
                ).fetchone()
            if row is None:
                return None
            target_id = str(row["lease_id"])
            conn.execute(
                "UPDATE leases SET worktree_state = ? WHERE lease_id = ?",
                ("torn_down", target_id),
            )
            updated = conn.execute("SELECT * FROM leases WHERE lease_id = ?", (target_id,)).fetchone()
            return self._row_to_lease(updated) if updated is not None else None

    def list_worktree_leases(self) -> list[LeaseRecord]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM leases WHERE worktree_path IS NOT NULL ORDER BY created_at_utc DESC"
            ).fetchall()
            return [self._row_to_lease(r) for r in rows]

    def get_lease(self, lease_id: str) -> LeaseRecord | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM leases WHERE lease_id = ?", (lease_id,)).fetchone()
            return self._row_to_lease(row) if row is not None else None

    def record_runner_run(
        self,
        *,
        run_id: str,
        stamp: str,
        lease_id: str | None,
        harness: str,
        model: str | None,
        wt_dir: str,
        log_path: str,
        worker_exit_code: int | None,
        gate_passed: bool | None,
        gate_exit_code: int | None,
        timed_out: bool,
        duration_ms: float,
        recorded_at_utc: str,
    ) -> None:
        with self._write_tx() as conn:
            conn.execute(
                """
                INSERT INTO runner_runs (
                    run_id, stamp, lease_id, harness, model, wt_dir, log_path,
                    worker_exit_code, gate_passed, gate_exit_code, timed_out,
                    duration_ms, recorded_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    stamp,
                    lease_id,
                    harness,
                    model,
                    wt_dir,
                    log_path,
                    worker_exit_code,
                    (1 if gate_passed else 0) if gate_passed is not None else None,
                    gate_exit_code,
                    1 if timed_out else 0,
                    duration_ms,
                    recorded_at_utc,
                ),
            )

    def list_runner_runs(self, *, lease_id: str | None = None) -> list[dict[str, Any]]:
        with self._connect() as conn:
            if lease_id is not None:
                rows = conn.execute(
                    "SELECT * FROM runner_runs WHERE lease_id = ? ORDER BY recorded_at_utc DESC",
                    (lease_id,),
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM runner_runs ORDER BY recorded_at_utc DESC").fetchall()
            return [dict(r) for r in rows]

    def _expire_overdue_leases_tx(self, conn: sqlite3.Connection, now_utc: datetime) -> int:
        # Crash-recovery TTL expiry applies to ACTIVE leases only; PENDING_POLL_RELEASE
        # leases remain accounted until a qualifying post-completion poll observes them.
        rows = conn.execute(
            "SELECT lease_id, expires_at_utc FROM leases WHERE state = ?",
            (LeaseState.ACTIVE.value,),
        ).fetchall()
        expired = 0
        now_str = format_utc(now_utc)
        for row in rows:
            if parse_utc(row["expires_at_utc"]) <= now_utc:
                conn.execute(
                    "UPDATE leases SET state = ?, released_at_utc = ? WHERE lease_id = ?",
                    (LeaseState.EXPIRED.value, now_str, row["lease_id"]),
                )
                expired += 1
        return expired

    def admit_route_atomically(
        self,
        *,
        request: RouteRequest,
        est_tokens: int,
        req_5h_bps: int,
        req_wk_bps: int,
        clock: Clock,
        resolutions: dict[QuotaProvider, ModelResolution],
        excluded: dict[QuotaProvider, tuple[str, ...]],
        config: LegionConfig,
    ) -> tuple[
        QuotaProvider | None,
        LeaseRecord | None,
        str | None,
        bool,
        dict[QuotaProvider, CandidateEvaluation],
    ]:
        """Atomically expire stale leases, check idempotency, evaluate constraints, and insert lease."""
        fingerprint = compute_request_fingerprint(
            request,
            est_tokens=est_tokens,
            req_5h_bps=req_5h_bps,
            req_wk_bps=req_wk_bps,
        )
        with self._write_tx(dry_run=request.dry_run) as conn:
            now_utc = clock.now_utc()
            self._expire_overdue_leases_tx(conn, now_utc)

            existing = conn.execute(
                """
                SELECT * FROM leases
                WHERE campaign_id = ? AND task_id = ? AND attempt_id = ?
                """,
                (request.campaign_id, request.task_id, request.attempt_id),
            ).fetchone()
            if existing is not None:
                lease = self._row_to_lease(existing)
                stored_fp = str(existing["request_fingerprint"])
                if (
                    lease.state in {LeaseState.ACTIVE, LeaseState.PENDING_POLL_RELEASE}
                    and stored_fp == fingerprint
                ):
                    disp_row = conn.execute(
                        "SELECT dispatch_id,model FROM dispatches WHERE lease_id = ?",
                        (lease.lease_id,),
                    ).fetchone()
                    if (
                        lease.provider in excluded
                        or disp_row is None
                        or disp_row["model"] != resolutions[lease.provider].model
                    ):
                        raise InvalidInputError("Existing lease no longer matches routing policy")
                    disp_id = str(disp_row["dispatch_id"])
                    return lease.provider, lease, disp_id, True, {}
                raise InvalidInputError(
                    f"Conflicting or terminal lease replay for "
                    f"({request.campaign_id}, {request.task_id}, {request.attempt_id}): "
                    f"existing state={lease.state.value}"
                )

            snapshots: dict[QuotaProvider, ProviderQuotaSnapshot | None] = {}
            for provider in (QuotaProvider.GOOGLE, QuotaProvider.OPENAI):
                row = conn.execute(
                    "SELECT * FROM provider_state WHERE provider = ?",
                    (provider.value,),
                ).fetchone()
                if row is None:
                    snapshots[provider] = None
                else:
                    snap, _ = _row_to_snapshot(
                        row,
                        now_utc=now_utc,
                        cache_ttl_sec=config.cache_ttl_sec,
                        max_stale_sec=config.max_stale_sec,
                        circuit_open=_is_circuit_open(row, now_utc),
                    )
                    snapshots[provider] = snap

            # Concurrency penalty counts ONLY ACTIVE leases; quota sums BOTH active & pending.
            inflight_by_provider: dict[QuotaProvider, InflightLoad] = {}
            for provider in (QuotaProvider.GOOGLE, QuotaProvider.OPENAI):
                agg = conn.execute(
                    """
                    SELECT
                        COALESCE(SUM(CASE WHEN state = ? THEN 1 ELSE 0 END), 0) AS active_cnt,
                        COALESCE(SUM(est_5h_bps), 0) AS sum_5h,
                        COALESCE(SUM(est_wk_bps), 0) AS sum_wk
                    FROM leases
                    WHERE provider = ? AND state IN (?, ?)
                    """,
                    (
                        LeaseState.ACTIVE.value,
                        provider.value,
                        LeaseState.ACTIVE.value,
                        LeaseState.PENDING_POLL_RELEASE.value,
                    ),
                ).fetchone()
                inflight_by_provider[provider] = InflightLoad(
                    active_leases=int(agg["active_cnt"]),
                    inflight_5h_bps=int(agg["sum_5h"]),
                    inflight_wk_bps=int(agg["sum_wk"]),
                )

            winner, evaluations = evaluate_and_select(
                excluded=excluded,
                request=request,
                snapshots=snapshots,
                inflight_by_provider=inflight_by_provider,
                est_tokens=est_tokens,
                req_5h_bps=req_5h_bps,
                req_wk_bps=req_wk_bps,
                now_utc=now_utc,
                config=config,
            )

            if winner is None or request.dry_run:
                return winner, None, None, False, evaluations

            lease_id = f"lease_{uuid.uuid4().hex[:16]}"
            dispatch_id = f"disp_{uuid.uuid4().hex[:16]}"
            expires_at = now_utc + timedelta(seconds=request.lease_ttl_sec)
            now_str = format_utc(now_utc)
            resolution = resolutions[winner]
            conn.execute(
                """
                INSERT INTO leases (
                    lease_id, campaign_id, task_id, attempt_id, provider,
                    est_5h_bps, est_wk_bps, state, created_at_utc, expires_at_utc,
                    request_fingerprint
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    lease_id,
                    request.campaign_id,
                    request.task_id,
                    request.attempt_id,
                    winner.value,
                    req_5h_bps,
                    req_wk_bps,
                    LeaseState.ACTIVE.value,
                    now_str,
                    format_utc(expires_at),
                    fingerprint,
                ),
            )
            _insert_dispatch(conn, dispatch_id, lease_id, request, resolution, now_str, fingerprint)
            created_lease = LeaseRecord(
                lease_id=lease_id,
                campaign_id=request.campaign_id,
                task_id=request.task_id,
                attempt_id=request.attempt_id,
                provider=winner,
                est_5h_bps=req_5h_bps,
                est_wk_bps=req_wk_bps,
                state=LeaseState.ACTIVE,
                created_at_utc=now_utc,
                expires_at_utc=expires_at,
            )
            return winner, created_lease, dispatch_id, False, evaluations

    def renew_lease(self, lease_id: str, *, extend_sec: int, clock: Clock) -> LeaseRecord:
        if extend_sec <= 0 or extend_sec > MAX_LEASE_TTL_SEC:
            raise InvalidInputError(f"extend_sec must be in [1, {MAX_LEASE_TTL_SEC}], got {extend_sec}")
        error_msg: str | None = None
        result: LeaseRecord | None = None
        with self._write_tx() as conn:
            now_utc = clock.now_utc()
            self._expire_overdue_leases_tx(conn, now_utc)
            row = conn.execute("SELECT * FROM leases WHERE lease_id = ?", (lease_id,)).fetchone()
            if row is None:
                error_msg = f"Lease not found: {lease_id!r}"
            else:
                lease = self._row_to_lease(row)
                if lease.state is not LeaseState.ACTIVE:
                    error_msg = f"Cannot renew lease {lease_id!r} in state {lease.state.value!r}"
                else:
                    new_expires = max(lease.expires_at_utc, now_utc) + timedelta(seconds=extend_sec)
                    conn.execute(
                        "UPDATE leases SET expires_at_utc = ? WHERE lease_id = ?",
                        (format_utc(new_expires), lease_id),
                    )
                    updated = conn.execute("SELECT * FROM leases WHERE lease_id = ?", (lease_id,)).fetchone()
                    if updated is None:
                        raise StorageError(f"Lease vanished during renew: {lease_id!r}")
                    result = self._row_to_lease(updated)
        if error_msg is not None:
            raise InvalidInputError(error_msg)
        if result is None:
            raise StorageError(f"Unexpected empty renew result for {lease_id!r}")
        return result

    def cancel_lease(self, lease_id: str, *, reason: str, clock: Clock) -> LeaseRecord:
        if not reason.strip():
            raise InvalidInputError("cancel reason must be non-empty")
        error_msg: str | None = None
        result: LeaseRecord | None = None
        with self._write_tx() as conn:
            now_utc = clock.now_utc()
            self._expire_overdue_leases_tx(conn, now_utc)
            row = conn.execute("SELECT * FROM leases WHERE lease_id = ?", (lease_id,)).fetchone()
            if row is None:
                error_msg = f"Lease not found: {lease_id!r}"
            else:
                lease = self._row_to_lease(row)
                if lease.state not in {LeaseState.ACTIVE, LeaseState.PENDING_POLL_RELEASE}:
                    error_msg = f"Cannot cancel lease {lease_id!r} in terminal state {lease.state.value!r}"
                else:
                    conn.execute(
                        """
                        UPDATE leases
                        SET state = ?, released_at_utc = ?, cancel_reason = ?
                        WHERE lease_id = ?
                        """,
                        (LeaseState.CANCELLED.value, format_utc(now_utc), reason.strip(), lease_id),
                    )
                    updated = conn.execute("SELECT * FROM leases WHERE lease_id = ?", (lease_id,)).fetchone()
                    if updated is None:
                        raise StorageError(f"Lease vanished during cancel: {lease_id!r}")
                    result = self._row_to_lease(updated)
        if error_msg is not None:
            raise InvalidInputError(error_msg)
        if result is None:
            raise StorageError(f"Unexpected empty cancel result for {lease_id!r}")
        return result

    def _row_to_dispatch(self, row: sqlite3.Row) -> DispatchRecord:
        keys = set(row.keys())
        raw_scope = row["egress_scope"] if "egress_scope" in keys else None
        scope: tuple[str, ...] = ()
        if raw_scope:
            try:
                parsed = json.loads(raw_scope)
            except json.JSONDecodeError as exc:
                raise StorageError(f"Corrupt egress_scope on dispatch {row['dispatch_id']!r}") from exc
            if not isinstance(parsed, list) or not all(isinstance(x, str) for x in parsed):
                raise StorageError(f"Corrupt egress_scope on dispatch {row['dispatch_id']!r}")
            scope = tuple(parsed)
        hb_raw = row["heartbeat_at_utc"] if "heartbeat_at_utc" in keys else None
        return DispatchRecord(
            egress_scope=scope,
            egress_auth_id=(row["egress_auth_id"] if "egress_auth_id" in keys else None),
            heartbeat_at_utc=parse_utc(hb_raw) if hb_raw else None,
            sensitivity=row["sensitivity"],
            assurance_tier=row["assurance_tier"],
            profile=row["profile"],
            profile_fingerprint=row["profile_fingerprint"],
            author_model=row["author_model"],
            author_provider=row["author_provider"],
            requires_shell=bool(row["requires_shell"]) if row["requires_shell"] is not None else None,
            dispatch_id=str(row["dispatch_id"]),
            lease_id=str(row["lease_id"]) if row["lease_id"] is not None else None,
            campaign_id=str(row["campaign_id"]),
            task_id=str(row["task_id"]),
            attempt_id=str(row["attempt_id"]),
            kind=TaskKind(row["kind"]),
            provider=Provider(row["provider"]),
            model=str(row["model"]),
            harness_alias=str(row["harness_alias"]),
            role=str(row["role"]),
            effort=str(row["effort"]),
            state=DispatchState(row["state"]),
            created_at_utc=parse_utc(row["created_at_utc"]),
            started_at_utc=parse_utc(row["started_at_utc"]) if row["started_at_utc"] else None,
            finished_at_utc=parse_utc(row["finished_at_utc"]) if row["finished_at_utc"] else None,
            exit_code=int(row["exit_code"]) if row["exit_code"] is not None else None,
            duration_sec=float(row["duration_sec"]) if row["duration_sec"] is not None else None,
            cmd_basename=str(row["cmd_basename"]) if row["cmd_basename"] is not None else None,
            input_tokens=int(row["input_tokens"]) if row["input_tokens"] is not None else None,
            cached_input_tokens=(
                int(row["cached_input_tokens"]) if row["cached_input_tokens"] is not None else None
            ),
            output_tokens=int(row["output_tokens"]) if row["output_tokens"] is not None else None,
            reasoning_tokens=int(row["reasoning_tokens"]) if row["reasoning_tokens"] is not None else None,
            total_tokens=int(row["total_tokens"]) if row["total_tokens"] is not None else None,
            cost_usd=float(row["cost_usd"]) if row["cost_usd"] is not None else None,
        )

    def admit_non_metered_dispatch(
        self,
        *,
        request: RouteRequest,
        resolution: ModelResolution,
        clock: Clock,
    ) -> tuple[str | None, bool]:
        """Persist or idempotently replay a dispatch row for non-metered (PRIME / LOCAL) routes."""
        fingerprint = compute_request_fingerprint(
            request,
            est_tokens=0,
            req_5h_bps=0,
            req_wk_bps=0,
        )
        with self._write_tx(dry_run=request.dry_run) as conn:
            existing = conn.execute(
                """
                SELECT * FROM dispatches
                WHERE campaign_id = ? AND task_id = ? AND attempt_id = ?
                """,
                (request.campaign_id, request.task_id, request.attempt_id),
            ).fetchone()
            if existing is not None:
                disp = self._row_to_dispatch(existing)
                stored_fp = str(existing["request_fingerprint"])
                if (
                    disp.provider is resolution.provider
                    and disp.state in {DispatchState.PENDING, DispatchState.RUNNING, DispatchState.COMPLETED}
                    and stored_fp == fingerprint
                ):
                    return disp.dispatch_id, True
                raise InvalidInputError(
                    f"Conflicting or terminal dispatch replay for "
                    f"({request.campaign_id}, {request.task_id}, {request.attempt_id}): "
                    f"existing state={disp.state.value}"
                )
            # Replay conflicts are validated identically for dry runs; only insertion is skipped.
            if request.dry_run:
                return None, False

            dispatch_id = f"disp_{uuid.uuid4().hex[:16]}"
            now_str = format_utc(clock.now_utc())
            _insert_dispatch(conn, dispatch_id, None, request, resolution, now_str, fingerprint)
            return dispatch_id, False

    def _select_dispatch_row(
        self,
        conn: sqlite3.Connection,
        *,
        dispatch_id: str | None,
        lease_id: str | None,
    ) -> sqlite3.Row:
        if dispatch_id is None and lease_id is None:
            raise InvalidInputError("Either dispatch_id or lease_id is required")
        if dispatch_id is not None:
            row: sqlite3.Row | None = conn.execute(
                "SELECT * FROM dispatches WHERE dispatch_id = ?",
                (dispatch_id,),
            ).fetchone()
            if row is None:
                raise InvalidInputError(f"Dispatch not found: {dispatch_id!r}")
            if lease_id is not None and row["lease_id"] != lease_id:
                raise InvalidInputError(f"Dispatch {dispatch_id!r} does not match lease_id {lease_id!r}")
            return row
        if lease_id is None:
            raise InvalidInputError("Either dispatch_id or lease_id is required")
        lease_row: sqlite3.Row | None = conn.execute(
            "SELECT * FROM dispatches WHERE lease_id = ?",
            (lease_id,),
        ).fetchone()
        if lease_row is None:
            raise InvalidInputError(f"No dispatch found for lease_id: {lease_id!r}")
        return lease_row

    def get_dispatch(
        self,
        *,
        dispatch_id: str | None = None,
        lease_id: str | None = None,
    ) -> DispatchRecord:
        with self._connect() as conn:
            row = self._select_dispatch_row(conn, dispatch_id=dispatch_id, lease_id=lease_id)
            return self._row_to_dispatch(row)

    def claim_dispatch_for_exec(
        self,
        *,
        dispatch_id: str | None = None,
        lease_id: str | None = None,
        cmd_basename: str,
        allowed_binaries: tuple[str, ...],
        now_utc: datetime,
    ) -> tuple[DispatchRecord, LeaseRecord | None]:
        """Atomically validate state, lease, and binary policy, then mark dispatch RUNNING."""
        with self._write_tx() as conn:
            self._expire_overdue_leases_tx(conn, now_utc)
            row = self._select_dispatch_row(conn, dispatch_id=dispatch_id, lease_id=lease_id)
            disp = self._row_to_dispatch(row)

            if disp.state is not DispatchState.PENDING:
                raise ExecPolicyError(
                    f"Dispatch {disp.dispatch_id!r} cannot be executed in state {disp.state.value!r}"
                )

            lease_rec: LeaseRecord | None = None
            if disp.lease_id is not None:
                lease_row = conn.execute(
                    "SELECT * FROM leases WHERE lease_id = ?",
                    (disp.lease_id,),
                ).fetchone()
                if lease_row is None:
                    raise ExecPolicyError(f"Backing lease {disp.lease_id!r} not found")
                lease_rec = self._row_to_lease(lease_row)
                if lease_rec.state is not LeaseState.ACTIVE:
                    raise ExecPolicyError(
                        f"Backing lease {disp.lease_id!r} is not active (state={lease_rec.state.value!r})"
                    )

            if cmd_basename not in allowed_binaries:
                allowed_str = ", ".join(allowed_binaries) if allowed_binaries else "(none configured)"
                raise ExecPolicyError(
                    f"Binary {cmd_basename!r} is not allowed for provider {disp.provider.value!r} "
                    f"(allowed: {allowed_str})"
                )

            conn.execute(
                """
                UPDATE dispatches
                SET state = ?, started_at_utc = ?, heartbeat_at_utc = ?, cmd_basename = ?
                WHERE dispatch_id = ?
                """,
                (
                    DispatchState.RUNNING.value,
                    format_utc(now_utc),
                    format_utc(now_utc),
                    cmd_basename,
                    disp.dispatch_id,
                ),
            )
            updated_row = conn.execute(
                "SELECT * FROM dispatches WHERE dispatch_id = ?",
                (disp.dispatch_id,),
            ).fetchone()
            if updated_row is None:
                raise StorageError(f"Dispatch vanished during claim: {disp.dispatch_id!r}")
            return self._row_to_dispatch(updated_row), lease_rec

    def finish_dispatch(
        self,
        dispatch_id: str,
        *,
        state: DispatchState,
        exit_code: int | None,
        duration_sec: float,
        finished_at_utc: datetime,
        input_tokens: int | None = None,
        cached_input_tokens: int | None = None,
        output_tokens: int | None = None,
        reasoning_tokens: int | None = None,
        total_tokens: int | None = None,
        cost_usd: float | None = None,
    ) -> DispatchRecord:
        with self._write_tx() as conn:
            conn.execute(
                """
                UPDATE dispatches
                SET state = ?, exit_code = ?, duration_sec = ?, finished_at_utc = ?,
                    input_tokens = ?, cached_input_tokens = ?, output_tokens = ?,
                    reasoning_tokens = ?, total_tokens = ?, cost_usd = ?
                WHERE dispatch_id = ?
                """,
                (
                    state.value,
                    exit_code,
                    round(duration_sec, 3),
                    format_utc(finished_at_utc),
                    input_tokens,
                    cached_input_tokens,
                    output_tokens,
                    reasoning_tokens,
                    total_tokens,
                    cost_usd,
                    dispatch_id,
                ),
            )
            updated_row = conn.execute(
                "SELECT * FROM dispatches WHERE dispatch_id = ?",
                (dispatch_id,),
            ).fetchone()
            if updated_row is None:
                raise StorageError(f"Dispatch not found during finish: {dispatch_id!r}")
            return self._row_to_dispatch(updated_row)

    def admit_prime_dispatch_atomically(
        self,
        *,
        request: RouteRequest,
        resolution: ModelResolution,
        max_concurrent_sessions: int,
        clock: Clock,
        stale_pending_sec: int = 3600,
        stale_running_sec: int = 900,
    ) -> tuple[str | None, bool, str | None]:
        """Atomically validate replay, expire abandoned reservations, check cooldown/capacity, and admit PRIME.

        Unclaimed PENDING reservations expire after ``stale_pending_sec``. RUNNING workers expire only
        when their heartbeat (or claim time) is older than ``stale_running_sec``, so a live worker that
        keeps heartbeating retains its slot regardless of total runtime.
        """
        now_utc = clock.now_utc()
        fingerprint = compute_request_fingerprint(request, est_tokens=0, req_5h_bps=0, req_wk_bps=0)
        pending_cutoff = format_utc(now_utc - timedelta(seconds=max(60, stale_pending_sec)))
        running_cutoff = format_utc(now_utc - timedelta(seconds=max(60, stale_running_sec)))

        with self._write_tx(dry_run=request.dry_run) as conn:
            # 1. Expire abandoned reservations and silent workers before any decision.
            conn.execute(
                """
                UPDATE dispatches
                SET state = ?, finished_at_utc = ?
                WHERE provider = ? AND (
                    (state = ? AND created_at_utc < ?)
                    OR (state = ? AND COALESCE(heartbeat_at_utc, started_at_utc, created_at_utc) < ?)
                )
                """,
                (
                    DispatchState.TIMED_OUT.value,
                    format_utc(now_utc),
                    Provider.PRIME.value,
                    DispatchState.PENDING.value,
                    pending_cutoff,
                    DispatchState.RUNNING.value,
                    running_cutoff,
                ),
            )

            cd_row = conn.execute(
                "SELECT * FROM provider_cooldowns WHERE provider = ? ORDER BY cooldown_until_utc DESC LIMIT 1",
                ("prime-intellect",),
            ).fetchone()
            cooldown_warn: str | None = None
            if cd_row is not None:
                until = parse_utc(str(cd_row["cooldown_until_utc"]))
                if now_utc < until:
                    rem = round((until - now_utc).total_seconds(), 1)
                    cooldown_warn = f"PRIME_RATE_LIMITED: cooling down for {rem}s"

            # 2. Replay validation: state, fingerprint, expiry, and cooldown must all permit reuse.
            existing = conn.execute(
                """
                SELECT * FROM dispatches
                WHERE campaign_id = ? AND task_id = ? AND attempt_id = ?
                """,
                (request.campaign_id, request.task_id, request.attempt_id),
            ).fetchone()
            if existing is not None:
                disp = self._row_to_dispatch(existing)
                if disp.provider is not resolution.provider or existing["request_fingerprint"] != fingerprint:
                    raise InvalidInputError(
                        "Attempt already routed with different parameters "
                        f"({request.campaign_id}/{request.task_id}/{request.attempt_id})"
                    )
                if disp.state in {DispatchState.TIMED_OUT, DispatchState.FAILED, DispatchState.CANCELLED}:
                    raise InvalidInputError(
                        f"Terminal dispatch replay for ({request.campaign_id}/{request.task_id}/"
                        f"{request.attempt_id}): existing state={disp.state.value}; use a new attempt_id"
                    )
                if disp.state is DispatchState.PENDING and cooldown_warn is not None:
                    # Unclaimed reservation cannot execute while cooling down; never report it as selected.
                    return None, False, cooldown_warn
                return disp.dispatch_id, True, None

            if cooldown_warn is not None:
                return None, False, f"{cooldown_warn}; falling back"

            cnt_row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM dispatches WHERE provider = ? AND state IN (?, ?)",
                (Provider.PRIME.value, DispatchState.PENDING.value, DispatchState.RUNNING.value),
            ).fetchone()
            active = int(cnt_row["cnt"]) if cnt_row is not None else 0
            if active >= max_concurrent_sessions:
                return (
                    None,
                    False,
                    f"PRIME_CONCURRENCY_SATURATED: {active}/{max_concurrent_sessions} active sessions; falling back",
                )

            if request.dry_run:
                return None, False, None

            dispatch_id = f"disp_{uuid.uuid4().hex[:16]}"
            _insert_dispatch(conn, dispatch_id, None, request, resolution, format_utc(now_utc), fingerprint)
            return dispatch_id, False, None

    def find_attempt_dispatch(
        self, *, campaign_id: str, task_id: str, attempt_id: str
    ) -> DispatchRecord | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM dispatches WHERE campaign_id = ? AND task_id = ? AND attempt_id = ?",
                (campaign_id, task_id, attempt_id),
            ).fetchone()
        return self._row_to_dispatch(row) if row is not None else None

    def heartbeat_dispatch(self, dispatch_id: str, *, now_utc: datetime) -> None:
        with self._write_tx() as conn:
            conn.execute(
                "UPDATE dispatches SET heartbeat_at_utc = ? WHERE dispatch_id = ? AND state = ?",
                (format_utc(now_utc), dispatch_id, DispatchState.RUNNING.value),
            )

    def set_dispatch_egress_auth(self, dispatch_id: str, auth_id: str) -> None:
        with self._write_tx() as conn:
            conn.execute(
                "UPDATE dispatches SET egress_auth_id = ? WHERE dispatch_id = ?",
                (auth_id, dispatch_id),
            )

    def get_campaign_sensitivity(self, campaign_id: str) -> str | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT sensitivity FROM campaigns WHERE campaign_id = ?", (campaign_id,)
            ).fetchone()
        return str(row["sensitivity"]) if row is not None else None

    def check_and_bind_campaign_sensitivity(
        self,
        *,
        campaign_id: str,
        requested: str,
        now_utc: datetime,
        dry_run: bool = False,
    ) -> str:
        """Bind a campaign's authoritative sensitivity on first use and reject unauthorized downgrades.

        Returns the authoritative stored sensitivity. Requests at the same or a stricter tier are
        accepted without modifying the stored value; looser requests raise ExecPolicyError.
        """
        if requested not in _SENSITIVITY_RANK:
            raise InvalidInputError(f"Invalid sensitivity tier: {requested!r}")
        with self._write_tx(dry_run=dry_run) as conn:
            row = conn.execute(
                "SELECT sensitivity FROM campaigns WHERE campaign_id = ?", (campaign_id,)
            ).fetchone()
            if row is None:
                now_str = format_utc(now_utc)
                conn.execute(
                    """
                    INSERT INTO campaigns (campaign_id, sensitivity, created_at_utc, updated_at_utc)
                    VALUES (?, ?, ?, ?)
                    """,
                    (campaign_id, requested, now_str, now_str),
                )
                return requested
            stored = str(row["sensitivity"])
            if _SENSITIVITY_RANK[requested] < _SENSITIVITY_RANK.get(stored, 2):
                raise ExecPolicyError(
                    f"Campaign {campaign_id!r} is classified {stored!r}; routing it as {requested!r} "
                    "requires `legion sensitivity reclassify` with human confirmation",
                    error_code="SENSITIVITY_DOWNGRADE_UNAUTHORIZED",
                )
            return stored

    def set_campaign_sensitivity(
        self,
        *,
        campaign_id: str,
        sensitivity: str,
        auth_id: str | None,
        now_utc: datetime,
    ) -> None:
        if sensitivity not in _SENSITIVITY_RANK:
            raise InvalidInputError(f"Invalid sensitivity tier: {sensitivity!r}")
        now_str = format_utc(now_utc)
        with self._write_tx() as conn:
            conn.execute(
                """
                INSERT INTO campaigns (campaign_id, sensitivity, created_at_utc, updated_at_utc, last_auth_id)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(campaign_id) DO UPDATE SET
                    sensitivity = excluded.sensitivity,
                    updated_at_utc = excluded.updated_at_utc,
                    last_auth_id = excluded.last_auth_id
                """,
                (campaign_id, sensitivity, now_str, now_str, auth_id),
            )

    def record_provider_cooldown(
        self,
        *,
        provider: str,
        model: str,
        cooldown_sec: int,
        reason: str,
        now_utc: datetime,
    ) -> datetime:
        until = now_utc + timedelta(seconds=max(1, cooldown_sec))
        with self._write_tx() as conn:
            conn.execute(
                """
                INSERT INTO provider_cooldowns (provider, model, cooldown_until_utc, reason, hit_count)
                VALUES (?, ?, ?, ?, 1)
                ON CONFLICT(provider, model) DO UPDATE SET
                    cooldown_until_utc = excluded.cooldown_until_utc,
                    reason = excluded.reason,
                    hit_count = provider_cooldowns.hit_count + 1
                """,
                (provider, model, format_utc(until), reason),
            )
        return until

    def get_active_cooldown(
        self,
        *,
        provider: str,
        model: str | None = None,
        now_utc: datetime,
    ) -> dict[str, object] | None:
        with self._connect() as conn:
            if model is not None:
                row = conn.execute(
                    "SELECT * FROM provider_cooldowns WHERE provider = ? AND model = ?",
                    (provider, model),
                ).fetchone()
            else:
                row = conn.execute(
                    "SELECT * FROM provider_cooldowns WHERE provider = ? ORDER BY cooldown_until_utc DESC LIMIT 1",
                    (provider,),
                ).fetchone()
        if row is None:
            return None
        until = parse_utc(str(row["cooldown_until_utc"]))
        if now_utc >= until:
            return None
        return {
            "provider": str(row["provider"]),
            "model": str(row["model"]),
            "cooldown_until_utc": str(row["cooldown_until_utc"]),
            "remaining_sec": round((until - now_utc).total_seconds(), 1),
            "reason": str(row["reason"]),
            "hit_count": int(row["hit_count"]),
        }

    def count_active_dispatches(self, provider: Provider, now_utc: datetime) -> int:
        with self._write_tx() as conn:
            self._expire_overdue_leases_tx(conn, now_utc)
            row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM dispatches WHERE provider = ? AND state IN (?, ?)",
                (provider.value, DispatchState.PENDING.value, DispatchState.RUNNING.value),
            ).fetchone()
        return int(row["cnt"]) if row is not None else 0

    def list_active_sessions(self, now_utc: datetime) -> dict[str, Any]:
        with self._write_tx() as conn:
            self._expire_overdue_leases_tx(conn, now_utc)
            lease_rows = conn.execute(
                "SELECT * FROM leases WHERE state IN (?, ?) ORDER BY created_at_utc DESC",
                (LeaseState.ACTIVE.value, LeaseState.PENDING_POLL_RELEASE.value),
            ).fetchall()
            disp_rows = conn.execute(
                "SELECT * FROM dispatches WHERE state IN (?, ?) ORDER BY created_at_utc DESC",
                (DispatchState.PENDING.value, DispatchState.RUNNING.value),
            ).fetchall()
            cd_rows = conn.execute(
                "SELECT * FROM provider_cooldowns ORDER BY cooldown_until_utc DESC"
            ).fetchall()

        active_cooldowns = []
        for row in cd_rows:
            until = parse_utc(str(row["cooldown_until_utc"]))
            if now_utc < until:
                active_cooldowns.append(
                    {
                        "provider": str(row["provider"]),
                        "model": str(row["model"]),
                        "cooldown_until_utc": str(row["cooldown_until_utc"]),
                        "remaining_sec": round((until - now_utc).total_seconds(), 1),
                        "reason": str(row["reason"]),
                        "hit_count": int(row["hit_count"]),
                    }
                )
        return {
            "as_of_utc": format_utc(now_utc),
            "active_leases": [self._row_to_lease(r).to_dict() for r in lease_rows],
            "active_dispatches": [self._row_to_dispatch(r).to_dict() for r in disp_rows],
            "active_cooldowns": active_cooldowns,
        }
