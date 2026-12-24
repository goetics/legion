"""SQLite WAL coordination store for monotonic quota snapshots, circuit breaker, and leases."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

from legion.domain.errors import InvalidInputError, StorageError
from legion.domain.models import (
    LeaseState,
    Provider,
    ProviderQuotaSnapshot,
    QuotaProvider,
    QuotaStatus,
    format_utc,
    parse_utc,
)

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
