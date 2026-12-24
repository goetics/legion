from datetime import UTC, datetime, timedelta
from pathlib import Path

from legion.config import LegionConfig
from legion.domain.errors import QuotaPollError
from legion.domain.models import (
    LeaseState,
    Provider,
    ProviderQuotaSnapshot,
    QuotaProvider,
    QuotaStatus,
    Sensitivity,
    format_utc,
)
from legion.service import LegionService
from legion.state.store import CoordStore


class FakeClock:
    def __init__(self, start: datetime) -> None:
        self._now = start
        self._mono = 100.0

    def now_utc(self) -> datetime:
        return self._now

    def monotonic(self) -> float:
        return self._mono

    def advance(self, seconds: float) -> None:
        self._now = self._now + timedelta(seconds=seconds)
        self._mono += seconds


class FakePoller:
    def __init__(self, provider: QuotaProvider, *, used_wk_bps: int = 2000, fail: bool = False) -> None:
        self.provider = provider
        self.used_wk_bps = used_wk_bps
        self.fail = fail
        self.calls = 0

    def poll(self, poll_started_at_utc: datetime) -> ProviderQuotaSnapshot:
        self.calls += 1
        if self.fail:
            raise QuotaPollError(f"{self.provider.value} synthetic outage")
        return ProviderQuotaSnapshot(
            provider=self.provider,
            status=QuotaStatus.FRESH,
            poll_started_at_utc=poll_started_at_utc,
            polled_at_utc=poll_started_at_utc + timedelta(seconds=1),
            used_5h_bps=1000 if self.provider is QuotaProvider.GOOGLE else None,
            reset_5h_at_utc=poll_started_at_utc + timedelta(hours=3)
            if self.provider is QuotaProvider.GOOGLE
            else None,
            used_wk_bps=self.used_wk_bps,
            reset_wk_at_utc=poll_started_at_utc + timedelta(days=5),
        )


def test_quota_cache_ttl_and_refresh(tmp_path: Path) -> None:
    clock = FakeClock(datetime(2026, 12, 24, 18, 0, 0, tzinfo=UTC))
    g_poller = FakePoller(QuotaProvider.GOOGLE, used_wk_bps=3000)
    o_poller = FakePoller(QuotaProvider.OPENAI, used_wk_bps=1000)
    svc = LegionService(
        config=LegionConfig(cache_ttl_sec=60),
        state_dir=tmp_path,
        clock=clock,
        agy_poller=g_poller,
        codex_poller=o_poller,
    )

    r1 = svc.get_quota()
    assert g_poller.calls == 1
    assert o_poller.calls == 1
    assert r1.providers[QuotaProvider.GOOGLE].status is QuotaStatus.FRESH

    clock.advance(30)
    r2 = svc.get_quota()
    assert g_poller.calls == 1
    assert o_poller.calls == 1
    assert r2.providers[QuotaProvider.GOOGLE].status is QuotaStatus.CACHED

    r3 = svc.get_quota(refresh=True)
    assert g_poller.calls == 2
    assert o_poller.calls == 2
    assert r3.providers[QuotaProvider.GOOGLE].status is QuotaStatus.FRESH


def test_circuit_breaker_and_stale_fallback(tmp_path: Path) -> None:
    clock = FakeClock(datetime(2026, 12, 24, 18, 0, 0, tzinfo=UTC))
    g_poller = FakePoller(QuotaProvider.GOOGLE, used_wk_bps=4000)
    o_poller = FakePoller(QuotaProvider.OPENAI, used_wk_bps=1500)
    svc = LegionService(
        config=LegionConfig(
            cache_ttl_sec=10,
            max_stale_sec=300,
            circuit_failure_threshold=3,
            circuit_cooldown_sec=60,
        ),
        state_dir=tmp_path,
        clock=clock,
        agy_poller=g_poller,
        codex_poller=o_poller,
    )

    svc.get_quota(providers=(QuotaProvider.GOOGLE,))
    assert g_poller.calls == 1

    # Trigger 3 consecutive failures -> circuit opens on 3rd failure.
    g_poller.fail = True
    for expected_failures in (1, 2, 3):
        clock.advance(20)
        res = svc.get_quota(providers=(QuotaProvider.GOOGLE,))
        snap = res.providers[QuotaProvider.GOOGLE]
        assert snap.status is QuotaStatus.DEGRADED
        assert snap.consecutive_failures == expected_failures
        assert snap.stale is True
        assert snap.used_wk_bps == 4000
    assert g_poller.calls == 4

    # While circuit is open (within 60s), poller is NOT invoked.
    clock.advance(15)
    res_open = svc.get_quota(providers=(QuotaProvider.GOOGLE,))
    assert g_poller.calls == 4
    assert res_open.providers[QuotaProvider.GOOGLE].status is QuotaStatus.DEGRADED

    # After cooldown expires and provider recovers, failures reset to 0.
    g_poller.fail = False
    g_poller.used_wk_bps = 4500
    clock.advance(50)
    res_rec = svc.get_quota(providers=(QuotaProvider.GOOGLE,))
    assert g_poller.calls == 5
    assert res_rec.providers[QuotaProvider.GOOGLE].status is QuotaStatus.FRESH
    assert res_rec.providers[QuotaProvider.GOOGLE].consecutive_failures == 0
    assert res_rec.providers[QuotaProvider.GOOGLE].used_wk_bps == 4500


def test_local_only_skips_cloud_polling(tmp_path: Path) -> None:
    clock = FakeClock(datetime(2026, 12, 24, 18, 0, 0, tzinfo=UTC))
    g_poller = FakePoller(QuotaProvider.GOOGLE)
    o_poller = FakePoller(QuotaProvider.OPENAI)
    svc = LegionService(
        config=LegionConfig(),
        state_dir=tmp_path,
        clock=clock,
        agy_poller=g_poller,
        codex_poller=o_poller,
    )
    res = svc.get_quota(sensitivity=Sensitivity.LOCAL_ONLY)
    assert g_poller.calls == 0
    assert o_poller.calls == 0
    assert res.providers == {}
    assert any("LOCAL_ONLY_EGRESS" in w for w in res.warnings)


def test_monotonic_snapshot_guard_and_post_completion_lease_release(tmp_path: Path) -> None:
    store = CoordStore(tmp_path / "coord.sqlite3")
    t0 = datetime(2026, 12, 24, 18, 0, 0, tzinfo=UTC)

    newer = ProviderQuotaSnapshot(
        provider=QuotaProvider.GOOGLE,
        status=QuotaStatus.FRESH,
        poll_started_at_utc=t0 + timedelta(seconds=20),
        polled_at_utc=t0 + timedelta(seconds=21),
        used_5h_bps=2000,
        reset_5h_at_utc=t0 + timedelta(hours=3),
        used_wk_bps=5000,
        reset_wk_at_utc=t0 + timedelta(days=4),
    )
    older = ProviderQuotaSnapshot(
        provider=QuotaProvider.GOOGLE,
        status=QuotaStatus.FRESH,
        poll_started_at_utc=t0 + timedelta(seconds=10),
        polled_at_utc=t0 + timedelta(seconds=25),
        used_5h_bps=1000,
        reset_5h_at_utc=t0 + timedelta(hours=3),
        used_wk_bps=4000,
        reset_wk_at_utc=t0 + timedelta(days=4),
    )

    store.record_poll_success(newer, accounting_lag_sec=5)
    kept, _ = store.record_poll_success(older, accounting_lag_sec=5)
    assert kept.used_wk_bps == 5000

    # Insert an active lease and mark it pending_poll_release at t0 + 30s.
    with store._write_tx() as conn:
        conn.execute(
            """
            INSERT INTO leases (
                lease_id, campaign_id, task_id, attempt_id, provider,
                est_5h_bps, est_wk_bps, state, created_at_utc, expires_at_utc
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "lease-1",
                "camp-1",
                "task-1",
                "att-1",
                "google",
                500,
                200,
                LeaseState.ACTIVE.value,
                format_utc(t0),
                format_utc(t0 + timedelta(seconds=1800)),
            ),
        )

    state = store.mark_lease_pending_poll_release(
        "lease-1",
        campaign_id="camp-1",
        task_id="task-1",
        attempt_id="att-1",
        provider=Provider.GOOGLE,
        completed_at_utc=t0 + timedelta(seconds=30),
    )
    assert state is LeaseState.PENDING_POLL_RELEASE

    # Poll started BEFORE completed_at + 5s lag must NOT release the lease.
    early_poll = ProviderQuotaSnapshot(
        provider=QuotaProvider.GOOGLE,
        status=QuotaStatus.FRESH,
        poll_started_at_utc=t0 + timedelta(seconds=32),
        polled_at_utc=t0 + timedelta(seconds=40),
        used_5h_bps=2500,
        reset_5h_at_utc=t0 + timedelta(hours=3),
        used_wk_bps=5100,
        reset_wk_at_utc=t0 + timedelta(days=4),
    )
    _, released_early = store.record_poll_success(early_poll, accounting_lag_sec=5)
    assert released_early == 0

    # Poll started AT/AFTER completed_at + 5s lag MUST release the lease.
    late_poll = ProviderQuotaSnapshot(
        provider=QuotaProvider.GOOGLE,
        status=QuotaStatus.FRESH,
        poll_started_at_utc=t0 + timedelta(seconds=36),
        polled_at_utc=t0 + timedelta(seconds=37),
        used_5h_bps=2600,
        reset_5h_at_utc=t0 + timedelta(hours=3),
        used_wk_bps=5200,
        reset_wk_at_utc=t0 + timedelta(days=4),
    )
    _, released_late = store.record_poll_success(late_poll, accounting_lag_sec=5)
    assert released_late == 1
