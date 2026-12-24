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

from legion.config import LegionConfig
from legion.domain.errors import InvalidInputError, StorageError
from legion.domain.models import (
    CandidateEvaluation,
    Clock,
    LeaseRecord,
    LeaseState,
    Provider,
    ProviderQuotaSnapshot,
    QuotaProvider,
    QuotaStatus,
    RouteRequest,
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
    UNIQUE(campaign_id, task_id, attempt_id)
);

CREATE INDEX IF NOT EXISTS idx_leases_provider_state ON leases(provider, state);
"""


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


class CoordStore:
    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path
        try:
            self._db_path.parent.mkdir(parents=True, exist_ok=True)
            with self._connect() as conn:
                conn.executescript(_SCHEMA_SQL)
                cols = {r["name"] for r in conn.execute("PRAGMA table_info(leases)").fetchall()}
                if "request_fingerprint" not in cols:
                    conn.execute("ALTER TABLE leases ADD COLUMN request_fingerprint TEXT NOT NULL DEFAULT ''")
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
    def _write_tx(self) -> Iterator[sqlite3.Connection]:
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                yield conn
                conn.execute("COMMIT")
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
        )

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
        config: LegionConfig,
    ) -> tuple[QuotaProvider | None, LeaseRecord | None, bool, dict[QuotaProvider, CandidateEvaluation]]:
        """Atomically expire stale leases, check idempotency, evaluate constraints, and insert lease."""
        fingerprint = compute_request_fingerprint(
            request,
            est_tokens=est_tokens,
            req_5h_bps=req_5h_bps,
            req_wk_bps=req_wk_bps,
        )
        with self._write_tx() as conn:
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
                    return lease.provider, lease, True, {}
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
                return winner, None, False, evaluations

            lease_id = f"lease_{uuid.uuid4().hex[:16]}"
            expires_at = now_utc + timedelta(seconds=request.lease_ttl_sec)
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
                    format_utc(now_utc),
                    format_utc(expires_at),
                    fingerprint,
                ),
            )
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
            return winner, created_lease, False, evaluations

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
