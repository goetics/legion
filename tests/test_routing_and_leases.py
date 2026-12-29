import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from legion.cli.main import main
from legion.config import ApprovalsConfig, LegionConfig
from legion.domain.errors import EXIT_INVALID_INPUT, EXIT_NO_ELIGIBLE_PROVIDER, EXIT_OK, InvalidInputError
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
from legion.routing.constraints import InflightLoad, evaluate_hard_constraints
from legion.routing.scoring import compute_pace_ratio, evaluate_and_select
from legion.service import LegionService

_ROUTING_APPROVALS = ApprovalsConfig(
    providers=("google", "openai", "prime-intellect", "local"),
    models=(
        "gemini-4-helium",
        "gemini-4-carbon",
        "gpt-6.2-sol",
        "gpt-6.3-astra",
        "intellect-4",
        "qwen4-35b-a3b",
    ),
    explicit=True,
)


class _FakeClock:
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


class _StaticPoller:
    def __init__(
        self,
        provider: QuotaProvider,
        *,
        used_wk_bps: int,
        used_5h_bps: int | None = None,
        reset_wk_days: float = 4.0,
    ) -> None:
        self.provider = provider
        self.used_wk_bps = used_wk_bps
        self.used_5h_bps = used_5h_bps
        self.reset_wk_days = reset_wk_days
        self.calls = 0

    def poll(self, poll_started_at_utc: datetime) -> ProviderQuotaSnapshot:
        self.calls += 1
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
            reset_wk_at_utc=poll_started_at_utc + timedelta(days=self.reset_wk_days),
        )


def _snap(
    provider: QuotaProvider,
    *,
    used_wk_bps: int,
    used_5h_bps: int | None = None,
    reset_days: float = 3.5,
) -> ProviderQuotaSnapshot:
    now = datetime(2026, 12, 24, 18, 0, 0, tzinfo=UTC)
    return ProviderQuotaSnapshot(
        provider=provider,
        status=QuotaStatus.FRESH,
        poll_started_at_utc=now,
        polled_at_utc=now,
        used_5h_bps=used_5h_bps,
        reset_5h_at_utc=now + timedelta(hours=3) if used_5h_bps is not None else None,
        used_wk_bps=used_wk_bps,
        reset_wk_at_utc=now + timedelta(days=reset_days),
    )


@pytest.mark.parametrize(
    ("used_wk_bps", "req_wk_bps", "kind", "expect_eligible", "expect_reason"),
    [
        # 84% + 3% = 87% -> 13% remaining <= 15% floor -> excluded for IMPLEMENTATION
        (8400, 300, TaskKind.IMPLEMENTATION, False, "WEEKLY_RESERVE_FLOOR"),
        # 85.00% exact + 0% -> 15.00% remaining <= 15% floor -> excluded for IMPLEMENTATION
        (8500, 0, TaskKind.IMPLEMENTATION, False, "WEEKLY_RESERVE_FLOOR"),
        # 84.99% + 0% -> 15.01% remaining > 15% floor -> eligible
        (8499, 0, TaskKind.IMPLEMENTATION, True, None),
        # Reviews can spend below the 15% implementation reserve floor
        (9000, 300, TaskKind.ADVERSARIAL_REVIEW, True, None),
        # Weekly exhaustion (100%) blocks even reviews
        (9800, 200, TaskKind.ADVERSARIAL_REVIEW, False, "WEEKLY_EXHAUSTED"),
    ],
)
def test_integer_bps_reserve_floor_boundaries(
    used_wk_bps: int,
    req_wk_bps: int,
    kind: TaskKind,
    expect_eligible: bool,  # noqa: FBT001
    expect_reason: str | None,
) -> None:
    req = RouteRequest(
        campaign_id="c1",
        task_id="t1",
        attempt_id="a1",
        kind=kind,
        sensitivity=Sensitivity.IN_HOUSE,
        author_provider=Provider.GOOGLE if kind is TaskKind.ADVERSARIAL_REVIEW else None,
    )
    eligible, reasons, _, _ = evaluate_hard_constraints(
        provider=QuotaProvider.OPENAI,
        request=req,
        snapshot=_snap(QuotaProvider.OPENAI, used_wk_bps=used_wk_bps),
        inflight=InflightLoad(),
        est_tokens=50_000,
        req_5h_bps=0,
        req_wk_bps=req_wk_bps,
        config=LegionConfig(),
    )
    assert eligible is expect_eligible
    if expect_reason is not None:
        assert expect_reason in reasons


def test_google_5h_cliff_spillover_and_projected_drip_feed_guard() -> None:
    now = datetime(2026, 12, 24, 18, 0, 0, tzinfo=UTC)
    req = RouteRequest(
        campaign_id="c1",
        task_id="t1",
        attempt_id="a1",
        kind=TaskKind.IMPLEMENTATION,
        sensitivity=Sensitivity.IN_HOUSE,
    )
    # Google 84% + 4% req = 88% -> hits 5h cliff, spills over to OpenAI.
    winner, evals = evaluate_and_select(
        request=req,
        snapshots={
            QuotaProvider.GOOGLE: _snap(QuotaProvider.GOOGLE, used_wk_bps=1000, used_5h_bps=8400),
            QuotaProvider.OPENAI: _snap(QuotaProvider.OPENAI, used_wk_bps=4000),
        },
        inflight_by_provider={},
        est_tokens=50_000,
        req_5h_bps=400,
        req_wk_bps=100,
        now_utc=now,
        config=LegionConfig(),
    )
    assert winner is QuotaProvider.OPENAI
    assert "GOOGLE_5H_CLIFF_GUARD" in evals[QuotaProvider.GOOGLE].excluded_reasons

    # Projected 5h usage (6900 + 200 = 7100 >= 7000) must NOT receive drip-feed bonus.
    _, evals_no_drip = evaluate_and_select(
        request=req,
        snapshots={
            QuotaProvider.GOOGLE: _snap(QuotaProvider.GOOGLE, used_wk_bps=2000, used_5h_bps=6900),
            QuotaProvider.OPENAI: _snap(QuotaProvider.OPENAI, used_wk_bps=2000),
        },
        inflight_by_provider={},
        est_tokens=50_000,
        req_5h_bps=200,
        req_wk_bps=100,
        now_utc=now,
        config=LegionConfig(),
    )
    g_eval = evals_no_drip[QuotaProvider.GOOGLE]
    assert g_eval.pace_ratio is not None
    assert g_eval.score is not None
    # Score should be pace_ratio + 0.02 affinity only (NO +0.15 drip bonus).
    assert abs(g_eval.score - (g_eval.pace_ratio + 0.02)) < 1e-6


def test_review_deadlock_and_high_assurance_code_review_and_context_guard() -> None:
    now = datetime(2026, 12, 24, 18, 0, 0, tzinfo=UTC)
    # Author is Google, context is >350k (excludes OpenAI) -> review deadlock (must NEVER pick Google).
    deadlock_req = RouteRequest(
        campaign_id="c1",
        task_id="t1",
        attempt_id="a1",
        kind=TaskKind.ADVERSARIAL_REVIEW,
        sensitivity=Sensitivity.IN_HOUSE,
        author_provider=Provider.GOOGLE,
    )
    winner, evals = evaluate_and_select(
        request=deadlock_req,
        snapshots={
            QuotaProvider.GOOGLE: _snap(QuotaProvider.GOOGLE, used_wk_bps=1000, used_5h_bps=1000),
            QuotaProvider.OPENAI: _snap(QuotaProvider.OPENAI, used_wk_bps=1000),
        },
        inflight_by_provider={},
        est_tokens=400_000,
        req_5h_bps=200,
        req_wk_bps=100,
        now_utc=now,
        config=LegionConfig(),
    )
    assert winner is None
    assert "CROSS_PROVIDER_REVIEW_INVARIANT" in evals[QuotaProvider.GOOGLE].excluded_reasons
    assert "OPENAI_CONTEXT_WINDOW_GUARD" in evals[QuotaProvider.OPENAI].excluded_reasons

    # High-assurance CODE_REVIEW with author=openai must exclude OpenAI.
    ha_review_req = RouteRequest(
        campaign_id="c1",
        task_id="t2",
        attempt_id="a1",
        kind=TaskKind.CODE_REVIEW,
        sensitivity=Sensitivity.IN_HOUSE,
        assurance_tier=AssuranceTier.HIGH_ASSURANCE,
        author_provider=Provider.OPENAI,
    )
    winner_ha, evals_ha = evaluate_and_select(
        request=ha_review_req,
        snapshots={
            QuotaProvider.GOOGLE: _snap(QuotaProvider.GOOGLE, used_wk_bps=4000, used_5h_bps=1000),
            QuotaProvider.OPENAI: _snap(QuotaProvider.OPENAI, used_wk_bps=1000),
        },
        inflight_by_provider={},
        est_tokens=50_000,
        req_5h_bps=200,
        req_wk_bps=100,
        now_utc=now,
        config=LegionConfig(),
    )
    assert winner_ha is QuotaProvider.GOOGLE
    assert "CROSS_PROVIDER_REVIEW_INVARIANT" in evals_ha[QuotaProvider.OPENAI].excluded_reasons


def test_local_only_and_prime_first_fast_paths(tmp_path: Path) -> None:
    clock = _FakeClock(datetime(2026, 12, 24, 18, 0, 0, tzinfo=UTC))
    g_poller = _StaticPoller(QuotaProvider.GOOGLE, used_wk_bps=2000, used_5h_bps=1000)
    o_poller = _StaticPoller(QuotaProvider.OPENAI, used_wk_bps=2000)
    svc = LegionService(
        config=LegionConfig(
            approvals=_ROUTING_APPROVALS,
        ),
        state_dir=tmp_path,
        clock=clock,
        agy_poller=g_poller,
        codex_poller=o_poller,
    )

    local_dec = svc.route(
        RouteRequest(
            campaign_id="c-local",
            task_id="t-local",
            attempt_id="a1",
            kind=TaskKind.IMPLEMENTATION,
            sensitivity=Sensitivity.LOCAL_ONLY,
        )
    )
    assert local_dec.selected is not None
    assert local_dec.selected.provider is Provider.LOCAL
    assert local_dec.lease_id is None
    assert g_poller.calls == 0
    assert o_poller.calls == 0

    prime_dec = svc.route(
        RouteRequest(
            campaign_id="c1",
            task_id="t-prime",
            attempt_id="a1",
            kind=TaskKind.IMPLEMENTATION,
            sensitivity=Sensitivity.NONSENSITIVE,
        )
    )
    assert prime_dec.selected is not None
    assert prime_dec.selected.provider is Provider.PRIME
    assert prime_dec.lease_id is None
    assert g_poller.calls == 0
    assert o_poller.calls == 0

    # Excluding PRIME routes to cloud and acquires a lease.
    cloud_dec = svc.route(
        RouteRequest(
            campaign_id="c1",
            task_id="t-cloud",
            attempt_id="a1",
            kind=TaskKind.IMPLEMENTATION,
            sensitivity=Sensitivity.NONSENSITIVE,
            allow_prime=False,
            requires_shell=False,
        )
    )
    assert cloud_dec.selected is not None
    assert cloud_dec.selected.provider in {Provider.GOOGLE, Provider.OPENAI}
    assert cloud_dec.lease_id is not None
    assert g_poller.calls == 1
    assert o_poller.calls == 1


def test_lease_idempotency_renew_cancel_expiry_and_pre_completion_poll_race(tmp_path: Path) -> None:
    clock = _FakeClock(datetime(2026, 12, 24, 18, 0, 0, tzinfo=UTC))
    # Google has 82% used (18% rem); OpenAI is exhausted (99% used).
    g_poller = _StaticPoller(QuotaProvider.GOOGLE, used_wk_bps=8200, used_5h_bps=1000)
    o_poller = _StaticPoller(QuotaProvider.OPENAI, used_wk_bps=9900)
    svc = LegionService(
        config=LegionConfig(
            approvals=_ROUTING_APPROVALS,
            accounting_lag_sec=5,
            cache_ttl_sec=60,
        ),
        state_dir=tmp_path,
        clock=clock,
        agy_poller=g_poller,
        codex_poller=o_poller,
    )

    req1 = RouteRequest(
        campaign_id="c1",
        task_id="t1",
        attempt_id="a1",
        kind=TaskKind.IMPLEMENTATION,
        sensitivity=Sensitivity.IN_HOUSE,
        requires_shell=False,
        est_wk_bps=200,
        est_5h_bps=200,
        lease_ttl_sec=600,
    )
    d1 = svc.route(req1)
    assert d1.selected is not None
    assert d1.selected.provider is Provider.GOOGLE
    assert d1.lease_id is not None
    assert d1.lease_replayed is False

    # Identical replay returns same lease_id.
    d1_replay = svc.route(req1)
    assert d1_replay.lease_id == d1.lease_id
    assert d1_replay.lease_replayed is True

    # Conflicting replay raises InvalidInputError.
    with pytest.raises(InvalidInputError, match="Conflicting"):
        svc.route(
            RouteRequest(
                campaign_id="c1",
                task_id="t1",
                attempt_id="a1",
                kind=TaskKind.IMPLEMENTATION,
                sensitivity=Sensitivity.IN_HOUSE,
                requires_shell=False,
                est_wk_bps=500,
                est_5h_bps=200,
            )
        )

    # A second concurrent task requesting 200 bps would drop Google to 1400 <= 1500 -> blocked!
    d2_blocked = svc.route(
        RouteRequest(
            campaign_id="c1",
            task_id="t2",
            attempt_id="a1",
            kind=TaskKind.IMPLEMENTATION,
            sensitivity=Sensitivity.IN_HOUSE,
            requires_shell=False,
            est_wk_bps=200,
            est_5h_bps=200,
        )
    )
    assert d2_blocked.selected is None
    assert "WEEKLY_RESERVE_FLOOR" in d2_blocked.candidates[QuotaProvider.GOOGLE].excluded_reasons

    # Renew lease extends expires_at_utc.
    renewed = svc.renew_lease(d1.lease_id, extend_sec=300)
    assert renewed.expires_at_utc == datetime(2026, 12, 24, 18, 15, 0, tzinfo=UTC)

    # Record attempt transitions lease to PENDING_POLL_RELEASE at t + 10s.
    clock.advance(10)
    rec = svc.record_attempt(
        AttemptEvent(
            event_id="evt-1",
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

    # Refresh poll started only 2s later (< 5s accounting lag) must NOT release the lease!
    clock.advance(2)
    q_early = svc.get_quota(providers=(QuotaProvider.GOOGLE,), refresh=True)
    assert q_early.released_leases == 0

    # Refresh poll started 6s after completion (>= 5s accounting lag) releases the lease!
    clock.advance(4)
    q_late = svc.get_quota(providers=(QuotaProvider.GOOGLE,), refresh=True)
    assert q_late.released_leases == 1

    # Now task t2 is admitted! Then cancel it and verify immediate release.
    d2_ok = svc.route(
        RouteRequest(
            campaign_id="c1",
            task_id="t2",
            attempt_id="a1",
            kind=TaskKind.IMPLEMENTATION,
            sensitivity=Sensitivity.IN_HOUSE,
            requires_shell=False,
            est_wk_bps=200,
            est_5h_bps=200,
            lease_ttl_sec=60,
        )
    )
    assert d2_ok.lease_id is not None
    cancelled = svc.cancel_lease(d2_ok.lease_id, reason="worker aborted")
    assert cancelled.state is LeaseState.CANCELLED

    # Crash recovery: acquire lease with 30s TTL, advance clock 35s without record/cancel -> expires!
    d3 = svc.route(
        RouteRequest(
            campaign_id="c1",
            task_id="t3",
            attempt_id="a1",
            kind=TaskKind.IMPLEMENTATION,
            sensitivity=Sensitivity.IN_HOUSE,
            requires_shell=False,
            est_wk_bps=200,
            est_5h_bps=200,
            lease_ttl_sec=30,
        )
    )
    assert d3.lease_id is not None
    clock.advance(35)
    d4 = svc.route(
        RouteRequest(
            campaign_id="c1",
            task_id="t4",
            attempt_id="a1",
            kind=TaskKind.IMPLEMENTATION,
            sensitivity=Sensitivity.IN_HOUSE,
            requires_shell=False,
            est_wk_bps=200,
            est_5h_bps=200,
        )
    )
    assert d4.selected is not None
    assert d4.selected.provider is Provider.GOOGLE


def test_competing_processes_atomic_admission(tmp_path: Path) -> None:
    """Six competing OS processes race for one remaining 200-bps slot above the 15% floor."""
    # Seed state with fresh Google snapshot at 8200 bps (1800 rem) and OpenAI at 9900 bps (100 rem).
    fake_agy = tmp_path / "fake_agy.py"
    fake_agy.write_text(
        """
import json
print(json.dumps({
    "status": "SUCCESS",
    "command": {"data": {"groups": [{"name": "Gemini Models", "buckets": [
        {"id": "gemini-weekly", "window": "weekly", "remaining_fraction": 0.18, "reset_time": "2026-12-30T00:00:00Z"},
        {"id": "gemini-5h", "window": "5h", "remaining_fraction": 0.90, "reset_time": "2026-12-24T22:00:00Z"},
    ]}]}}
}))
""",
        encoding="utf-8",
    )
    fake_codex = tmp_path / "fake_codex.py"
    fake_codex.write_text(
        """
import json, sys
r1 = json.loads(sys.stdin.readline())
print(json.dumps({"jsonrpc": "2.0", "id": r1["id"], "result": {}}), flush=True)
sys.stdin.readline()
r2 = json.loads(sys.stdin.readline())
print(json.dumps({"jsonrpc": "2.0", "id": r2["id"], "result": {"rateLimits": {
    "primary": {"usedPercent": 99, "windowDurationMins": 10080, "resetsAt": 1798729074},
    "secondary": None,
}}}), flush=True)
sys.stdin.read()
""",
        encoding="utf-8",
    )
    cfg = tmp_path / "config.toml"
    cfg.write_text(
        """[approvals]
providers=["google","openai","prime-intellect","local"]
models=["gemini-4-helium","gemini-4-carbon","gpt-6.2-sol","gpt-6.3-astra","intellect-4","qwen4-35b-a3b"]
"""
        f"[quota]\ncache_ttl_sec = 300\nagy_cmd = [{sys.executable!r}, {str(fake_agy)!r}]\n"
        f"codex_cmd = [{sys.executable!r}, {str(fake_codex)!r}]\n",
        encoding="utf-8",
    )
    state_dir = tmp_path / "state"

    # Warm the snapshot cache once.
    rc_warm = main(["--state-dir", str(state_dir), "--config", str(cfg), "--json", "quota"])
    assert rc_warm == EXIT_OK

    def _invoke_worker(idx: int) -> tuple[int, dict[str, object]]:
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "legion.cli.main",
                "--state-dir",
                str(state_dir),
                "--config",
                str(cfg),
                "--json",
                "route",
                "--campaign-id",
                "race-camp",
                "--no-shell-required",
                "--task-id",
                f"race-task-{idx}",
                "--attempt-id",
                "a1",
                "--kind",
                "IMPLEMENTATION",
                "--sensitivity",
                "in_house",
                "--est-wk-bps",
                "200",
                "--est-5h-bps",
                "200",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        return proc.returncode, json.loads(proc.stdout)

    with ThreadPoolExecutor(max_workers=6) as pool:
        outcomes = list(pool.map(_invoke_worker, range(6)))

    admitted = [out for rc, out in outcomes if rc == EXIT_OK]
    blocked = [out for rc, out in outcomes if rc == EXIT_NO_ELIGIBLE_PROVIDER]
    assert len(admitted) == 1, f"Expected exactly 1 winner, got {len(admitted)}: {outcomes}"
    assert len(blocked) == 5, f"Expected 5 blocked, got {len(blocked)}: {outcomes}"


def test_cli_route_and_lease_subcommands(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rc_missing = main(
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
            "in_house",
        ]
    )
    assert rc_missing == EXIT_INVALID_INPUT
    err = json.loads(capsys.readouterr().out)
    assert err["error"]["code"] == "INVALID_INPUT"

    pace = compute_pace_ratio(
        projected_rem_wk_bps=5000,
        reset_wk_at_utc=datetime(2026, 12, 28, 6, 0, 0, tzinfo=UTC),
        now_utc=datetime(2026, 12, 24, 18, 0, 0, tzinfo=UTC),
    )
    assert abs(pace - 1.0) < 1e-6
