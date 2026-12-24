import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from legion.cli.main import main
from legion.config import LegionConfig
from legion.domain.errors import (
    EXIT_INVALID_INPUT,
    EXIT_NO_ELIGIBLE_PROVIDER,
    EXIT_OK,
    InvalidInputError,
)
from legion.domain.models import (
    AssuranceTier,
    AttemptEvent,
    LeaseState,
    Outcome,
    Provider,
    ProviderQuotaSnapshot,
    QuotaProvider,
    QuotaStatus,
    RouteRequest,
    Sensitivity,
    TaskKind,
)
from legion.service import LegionService


class _StepClock:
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


class _FixedPoller:
    def __init__(self, provider: QuotaProvider, *, used_wk_bps: int, used_5h_bps: int | None = None) -> None:
        self.provider = provider
        self.used_wk_bps = used_wk_bps
        self.used_5h_bps = used_5h_bps

    def poll(self, poll_started_at_utc: datetime) -> ProviderQuotaSnapshot:
        return ProviderQuotaSnapshot(
            provider=self.provider,
            status=QuotaStatus.FRESH,
            poll_started_at_utc=poll_started_at_utc,
            polled_at_utc=poll_started_at_utc + timedelta(seconds=1),
            used_5h_bps=self.used_5h_bps,
            reset_5h_at_utc=poll_started_at_utc + timedelta(hours=3)
            if self.used_5h_bps is not None
            else None,
            used_wk_bps=self.used_wk_bps,
            reset_wk_at_utc=poll_started_at_utc + timedelta(days=4),
        )


def test_conflicting_replay_with_different_author_or_tokens_rejected(tmp_path: Path) -> None:
    clock = _StepClock(datetime(2026, 12, 24, 18, 0, 0, tzinfo=UTC))
    svc = LegionService(
        config=LegionConfig(),
        state_dir=tmp_path,
        clock=clock,
        agy_poller=_FixedPoller(QuotaProvider.GOOGLE, used_wk_bps=8000, used_5h_bps=1000),
        codex_poller=_FixedPoller(QuotaProvider.OPENAI, used_wk_bps=1000),
    )
    d1 = svc.route(
        RouteRequest(
            campaign_id="c1",
            task_id="t1",
            attempt_id="a1",
            kind=TaskKind.ADVERSARIAL_REVIEW,
            sensitivity=Sensitivity.IN_HOUSE,
            author_provider=Provider.GOOGLE,
            est_tokens=50_000,
        )
    )
    assert d1.selected is not None
    assert d1.selected.provider is Provider.OPENAI

    # Replay changing author_provider to openai MUST fail (not bypass cross-provider constraint).
    with pytest.raises(InvalidInputError, match="Conflicting"):
        svc.route(
            RouteRequest(
                campaign_id="c1",
                task_id="t1",
                attempt_id="a1",
                kind=TaskKind.ADVERSARIAL_REVIEW,
                sensitivity=Sensitivity.IN_HOUSE,
                author_provider=Provider.OPENAI,
                est_tokens=50_000,
            )
        )

    # Replay changing est_tokens to 350001 MUST fail.
    with pytest.raises(InvalidInputError, match="Conflicting"):
        svc.route(
            RouteRequest(
                campaign_id="c1",
                task_id="t1",
                attempt_id="a1",
                kind=TaskKind.ADVERSARIAL_REVIEW,
                sensitivity=Sensitivity.IN_HOUSE,
                author_provider=Provider.GOOGLE,
                est_tokens=350_001,
            )
        )


def test_local_only_blocks_self_review(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rc = main(
        [
            "--state-dir",
            str(tmp_path),
            "--json",
            "route",
            "--campaign-id",
            "c1",
            "--task-id",
            "t1",
            "--attempt-id",
            "a1",
            "--kind",
            "ADVERSARIAL_REVIEW",
            "--sensitivity",
            "local_only",
            "--author-provider",
            "local",
        ]
    )
    assert rc == EXIT_NO_ELIGIBLE_PROVIDER
    out = json.loads(capsys.readouterr().out)
    assert out["decision"] == "NO_ELIGIBLE_PROVIDER"
    assert any("LOCAL_ONLY_SELF_REVIEW_BLOCKED" in w for w in out["warnings"])


def test_pending_poll_release_survives_ttl_and_does_not_incur_concurrency_penalty(tmp_path: Path) -> None:
    clock = _StepClock(datetime(2026, 12, 24, 18, 0, 0, tzinfo=UTC))
    svc = LegionService(
        config=LegionConfig(accounting_lag_sec=5),
        state_dir=tmp_path,
        clock=clock,
        agy_poller=_FixedPoller(QuotaProvider.GOOGLE, used_wk_bps=8200, used_5h_bps=1000),
        codex_poller=_FixedPoller(QuotaProvider.OPENAI, used_wk_bps=9900),
    )
    d1 = svc.route(
        RouteRequest(
            campaign_id="c1",
            task_id="t1",
            attempt_id="a1",
            kind=TaskKind.IMPLEMENTATION,
            sensitivity=Sensitivity.IN_HOUSE,
            est_wk_bps=200,
            est_5h_bps=200,
            lease_ttl_sec=30,
        )
    )
    assert d1.lease_id is not None

    # Complete at t=29s -> enters PENDING_POLL_RELEASE.
    clock.advance(29)
    rec = svc.record_attempt(
        AttemptEvent(
            event_id="evt-pend",
            recorded_at_utc=clock.now_utc(),
            campaign_id="c1",
            task_id="t1",
            attempt_id="a1",
            provider=Provider.GOOGLE,
            model="google/gemini-4-helium",
            kind=TaskKind.IMPLEMENTATION,
            outcome=Outcome.ACCEPTED,
            lease_id=d1.lease_id,
        )
    )
    assert rec.lease_state is LeaseState.PENDING_POLL_RELEASE

    # Advance past original 30s TTL (to t=40s) WITHOUT a qualifying poll ->
    # quota reservation MUST still be held (second 200-bps task blocked!),
    # while active_leases for concurrency penalty MUST be 0.
    clock.advance(11)
    d2 = svc.route(
        RouteRequest(
            campaign_id="c1",
            task_id="t2",
            attempt_id="a1",
            kind=TaskKind.IMPLEMENTATION,
            sensitivity=Sensitivity.IN_HOUSE,
            est_wk_bps=200,
            est_5h_bps=200,
        )
    )
    assert d2.selected is None
    g_cand = d2.candidates[QuotaProvider.GOOGLE]
    assert g_cand.inflight_wk_bps == 200
    assert g_cand.active_leases == 0
    assert "WEEKLY_RESERVE_FLOOR" in g_cand.excluded_reasons


def test_failed_renewal_persists_expiry_and_oversized_ttl_exits_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    clock = _StepClock(datetime(2026, 12, 24, 18, 0, 0, tzinfo=UTC))
    svc = LegionService(
        config=LegionConfig(),
        state_dir=tmp_path,
        clock=clock,
        agy_poller=_FixedPoller(QuotaProvider.GOOGLE, used_wk_bps=1000, used_5h_bps=1000),
        codex_poller=_FixedPoller(QuotaProvider.OPENAI, used_wk_bps=1000),
    )
    d1 = svc.route(
        RouteRequest(
            campaign_id="c1",
            task_id="t1",
            attempt_id="a1",
            kind=TaskKind.IMPLEMENTATION,
            sensitivity=Sensitivity.IN_HOUSE,
            lease_ttl_sec=10,
        )
    )
    assert d1.lease_id is not None

    # Advance past TTL; renew must fail AND persist EXPIRED state (not rollback to ACTIVE).
    clock.advance(20)
    with pytest.raises(InvalidInputError, match="expired"):
        svc.renew_lease(d1.lease_id, extend_sec=60)

    state_after = svc._store.verify_lease_ownership(
        d1.lease_id,
        campaign_id="c1",
        task_id="t1",
        attempt_id="a1",
        provider=Provider.GOOGLE,
    )
    assert state_after is LeaseState.EXPIRED

    # Oversized TTL via CLI exits 2 (never OverflowError).
    rc_big = main(
        [
            "--state-dir",
            str(tmp_path),
            "--json",
            "route",
            "--campaign-id",
            "c1",
            "--task-id",
            "t-big",
            "--attempt-id",
            "a1",
            "--kind",
            "IMPLEMENTATION",
            "--sensitivity",
            "in_house",
            "--lease-ttl",
            "1000000000000",
        ]
    )
    assert rc_big == EXIT_INVALID_INPUT
    assert json.loads(capsys.readouterr().out)["error"]["code"] == "INVALID_INPUT"


def test_cli_lease_renew_and_cancel_roundtrip(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    # Seed a live lease directly via service, then exercise CLI `lease renew` and `lease cancel`.
    svc = LegionService(
        config=LegionConfig(),
        state_dir=tmp_path,
        agy_poller=_FixedPoller(QuotaProvider.GOOGLE, used_wk_bps=1000, used_5h_bps=1000),
        codex_poller=_FixedPoller(QuotaProvider.OPENAI, used_wk_bps=5000),
    )
    dec = svc.route(
        RouteRequest(
            campaign_id="c-cli",
            task_id="t-cli",
            attempt_id="a1",
            kind=TaskKind.IMPLEMENTATION,
            sensitivity=Sensitivity.IN_HOUSE,
            assurance_tier=AssuranceTier.STANDARD,
        )
    )
    assert dec.lease_id is not None

    rc_renew = main(
        [
            "--state-dir",
            str(tmp_path),
            "--json",
            "lease",
            "renew",
            "--lease-id",
            dec.lease_id,
            "--extend-sec",
            "300",
        ]
    )
    assert rc_renew == EXIT_OK
    renew_out = json.loads(capsys.readouterr().out)
    assert renew_out["lease"]["state"] == "active"

    rc_cancel = main(
        [
            "--state-dir",
            str(tmp_path),
            "--json",
            "lease",
            "cancel",
            "--lease-id",
            dec.lease_id,
            "--reason",
            "aborted by test",
        ]
    )
    assert rc_cancel == EXIT_OK
    cancel_out = json.loads(capsys.readouterr().out)
    assert cancel_out["lease"]["state"] == "cancelled"
    assert cancel_out["lease"]["cancel_reason"] == "aborted by test"
