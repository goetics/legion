import json
import os
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from legion.cli.main import main
from legion.config import LegionConfig, load_config
from legion.domain.errors import (
    EXIT_INVALID_INPUT,
    EXIT_STORAGE_ERROR,
    ConfigError,
    InvalidInputError,
    QuotaParseError,
    QuotaPollError,
    StorageError,
)
from legion.domain.models import (
    AttemptEvent,
    LeaseState,
    Outcome,
    Provider,
    ProviderQuotaSnapshot,
    QuotaProvider,
    QuotaStatus,
    TaskKind,
    format_utc,
)
from legion.quota.agy import parse_agy_usage
from legion.quota.codex import CodexPoller, parse_codex_ratelimits
from legion.service import LegionService
from legion.state.store import CoordStore
from legion.telemetry.logger import TelemetryLogger


class _HugeErrorPoller:
    def poll(self, poll_started_at_utc: datetime) -> ProviderQuotaSnapshot:
        raise QuotaPollError("E" * 5000)


class _OkPoller:
    def __init__(self, provider: QuotaProvider) -> None:
        self._provider = provider
        self.calls = 0

    def poll(self, poll_started_at_utc: datetime) -> ProviderQuotaSnapshot:
        self.calls += 1
        return ProviderQuotaSnapshot(
            provider=self._provider,
            status=QuotaStatus.FRESH,
            poll_started_at_utc=poll_started_at_utc,
            polled_at_utc=poll_started_at_utc + timedelta(seconds=1),
            used_5h_bps=500 if self._provider is QuotaProvider.GOOGLE else None,
            reset_5h_at_utc=None,
            used_wk_bps=2000,
            reset_wk_at_utc=poll_started_at_utc + timedelta(days=5),
        )


@pytest.mark.parametrize(
    "rate_limits",
    [
        # 3-day window is NOT 10080 minutes
        {"primary": {"usedPercent": 10, "windowDurationMins": 4320}, "secondary": None},
        # Durationless secondary must fail closed
        {"primary": {"usedPercent": 10, "windowDurationMins": 300}, "secondary": {"usedPercent": 20}},
        # Ambiguous: both primary and secondary weekly
        {
            "primary": {"usedPercent": 10, "windowDurationMins": 10080},
            "secondary": {"usedPercent": 20, "windowDurationMins": 10080},
        },
    ],
)
def test_codex_rejects_non_10080_and_ambiguous_layouts(rate_limits: dict[str, object]) -> None:
    now = datetime(2026, 12, 24, 18, 0, 0, tzinfo=UTC)
    with pytest.raises(QuotaParseError):
        parse_codex_ratelimits(
            {"id": 2, "result": {"rateLimits": rate_limits}}, poll_started_at_utc=now, polled_at_utc=now
        )


def test_codex_rejects_server_request_with_matching_id_and_requires_open_stdin(tmp_path: Path) -> None:
    script = tmp_path / "fake_codex_req.py"
    script.write_text(
        """
import json, sys

req1 = json.loads(sys.stdin.readline())
# Emit a server-initiated request with id=1 (has 'method', no 'result') — must be ignored!
sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": 1, "method": "server/ping", "params": {}}) + "\\n")
sys.stdout.flush()

# Now send real initialize response.
sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": req1["id"], "result": {"ok": True}}) + "\\n")
sys.stdout.flush()

# Verify stdin is still open for initialized + rateLimits/read.
line2 = sys.stdin.readline()
assert line2, "stdin closed prematurely before initialized"
line3 = sys.stdin.readline()
assert line3, "stdin closed prematurely before rateLimits/read"
req2 = json.loads(line3)
sys.stdout.write(json.dumps({
    "jsonrpc": "2.0",
    "id": req2["id"],
    "result": {
        "rateLimits": {
            "primary": {"usedPercent": 15, "windowDurationMins": 10080, "resetsAt": 1798729074},
            "secondary": None,
        }
    },
}) + "\\n")
sys.stdout.flush()
sys.stdin.read()
""",
        encoding="utf-8",
    )
    poller = CodexPoller(cmd=(sys.executable, str(script)), init_timeout_sec=3.0, read_timeout_sec=2.0)
    snap = poller.poll(datetime(2026, 12, 24, 18, 0, 0, tzinfo=UTC))
    assert snap.used_wk_bps == 1500


def test_out_of_order_failures_and_successes_preserve_monotonic_breaker(tmp_path: Path) -> None:
    store = CoordStore(tmp_path / "coord.sqlite3")
    t0 = datetime(2026, 12, 24, 18, 0, 0, tzinfo=UTC)

    # Newer poll succeeds at t0 + 20s.
    newer_ok = ProviderQuotaSnapshot(
        provider=QuotaProvider.GOOGLE,
        status=QuotaStatus.FRESH,
        poll_started_at_utc=t0 + timedelta(seconds=20),
        polled_at_utc=t0 + timedelta(seconds=21),
        used_5h_bps=1000,
        reset_5h_at_utc=None,
        used_wk_bps=3000,
        reset_wk_at_utc=t0 + timedelta(days=5),
    )
    store.record_poll_success(newer_ok, accounting_lag_sec=5)

    # Three older polls fail AFTER newer_ok -> must NOT increment consecutive_failures or open circuit.
    for offset in (5, 10, 15):
        snap = store.record_poll_failure(
            QuotaProvider.GOOGLE,
            poll_started_at_utc=t0 + timedelta(seconds=offset),
            now_utc=t0 + timedelta(seconds=25),
            error_msg="stale timeout",
            failure_threshold=3,
            cooldown_sec=60,
            max_stale_sec=900,
        )
        assert snap.consecutive_failures == 0
        assert snap.used_wk_bps == 3000

    # Newer failure at t0 + 30s increments failures; an older success at t0 + 25s must NOT clear it.
    f1 = store.record_poll_failure(
        QuotaProvider.GOOGLE,
        poll_started_at_utc=t0 + timedelta(seconds=30),
        now_utc=t0 + timedelta(seconds=31),
        error_msg="real failure",
        failure_threshold=3,
        cooldown_sec=60,
        max_stale_sec=900,
    )
    assert f1.consecutive_failures == 1

    older_ok = ProviderQuotaSnapshot(
        provider=QuotaProvider.GOOGLE,
        status=QuotaStatus.FRESH,
        poll_started_at_utc=t0 + timedelta(seconds=25),
        polled_at_utc=t0 + timedelta(seconds=32),
        used_5h_bps=500,
        reset_5h_at_utc=None,
        used_wk_bps=2500,
        reset_wk_at_utc=t0 + timedelta(days=5),
    )
    kept, _ = store.record_poll_success(older_ok, accounting_lag_sec=5, max_stale_sec=900)
    assert kept.consecutive_failures == 1
    assert kept.used_wk_bps == 3000


def test_rejected_attempt_and_ownership_mismatch_do_not_mutate_lease(tmp_path: Path) -> None:
    svc = LegionService(config=LegionConfig(), state_dir=tmp_path)
    t0 = datetime(2026, 12, 24, 18, 0, 0, tzinfo=UTC)
    with svc._store._write_tx() as conn:
        conn.execute(
            """
            INSERT INTO leases (
                lease_id, campaign_id, task_id, attempt_id, provider,
                est_5h_bps, est_wk_bps, state, created_at_utc, expires_at_utc
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "lease-own",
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

    # Oversized model must fail BEFORE mutating the lease.
    with pytest.raises(InvalidInputError):
        svc.record_attempt(
            AttemptEvent(
                event_id="evt-huge-model",
                recorded_at_utc=t0,
                campaign_id="camp-1",
                task_id="task-1",
                attempt_id="att-1",
                provider=Provider.GOOGLE,
                model="m" * 4000,
                kind=TaskKind.IMPLEMENTATION,
                outcome=Outcome.ACCEPTED,
                lease_id="lease-own",
            )
        )

    # Wrong task_id/provider referencing lease-own must be rejected.
    with pytest.raises(InvalidInputError, match="ownership mismatch"):
        svc.record_attempt(
            AttemptEvent(
                event_id="evt-wrong-owner",
                recorded_at_utc=t0,
                campaign_id="camp-1",
                task_id="task-OTHER",
                attempt_id="att-1",
                provider=Provider.GOOGLE,
                model="google/gemini-4-neon",
                kind=TaskKind.IMPLEMENTATION,
                outcome=Outcome.ACCEPTED,
                lease_id="lease-own",
            )
        )

    # Lease must still be ACTIVE.
    state = svc._store.verify_lease_ownership(
        "lease-own",
        campaign_id="camp-1",
        task_id="task-1",
        attempt_id="att-1",
        provider=Provider.GOOGLE,
    )
    assert state is LeaseState.ACTIVE


def test_service_string_local_only_and_huge_provider_error_do_not_break_fallback(tmp_path: Path) -> None:
    o_poller = _OkPoller(QuotaProvider.OPENAI)
    svc = LegionService(
        config=LegionConfig(),
        state_dir=tmp_path,
        agy_poller=_HugeErrorPoller(),
        codex_poller=o_poller,
    )

    # String "local_only" must be normalized and skip cloud polling.
    res_local = svc.get_quota(sensitivity="local_only")
    assert res_local.providers == {}
    assert o_poller.calls == 0

    # Invalid sensitivity string must raise InvalidInputError.
    with pytest.raises(InvalidInputError):
        svc.get_quota(sensitivity="bogus_tier")

    # 5000-byte Google error must be truncated cleanly and NOT abort OpenAI polling.
    res = svc.get_quota(sensitivity="in_house")
    assert res.providers[QuotaProvider.GOOGLE].status is QuotaStatus.UNAVAILABLE
    assert res.providers[QuotaProvider.OPENAI].status is QuotaStatus.FRESH
    assert o_poller.calls == 1


def test_agy_malformed_types_and_config_nan_rejected(tmp_path: Path) -> None:
    now = datetime(2026, 12, 24, 18, 0, 0, tzinfo=UTC)
    bad_array_id = json.dumps(
        {
            "status": "SUCCESS",
            "command": {
                "data": {
                    "groups": [
                        {
                            "name": "Other",
                            "buckets": [
                                {"id": ["unhashable"], "window": "weekly", "remaining_fraction": 0.5}
                            ],
                        }
                    ]
                }
            },
        }
    )
    with pytest.raises(QuotaParseError):
        parse_agy_usage(bad_array_id, poll_started_at_utc=now, polled_at_utc=now)

    huge_int = (
        '{"status":"SUCCESS","command":{"data":{"groups":[{"name":"Gemini Models","buckets":[{"id":"gemini-weekly","window":"weekly","remaining_fraction":'
        + ("9" * 400)
        + '},{"id":"gemini-5h","window":"5h","remaining_fraction":0.5}]}]}}}'
    )
    with pytest.raises(QuotaParseError):
        parse_agy_usage(huge_int, poll_started_at_utc=now, polled_at_utc=now)

    nan_cfg = tmp_path / "nan.toml"
    nan_cfg.write_text("[quota]\nagy_timeout_sec = nan\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="finite"):
        load_config(nan_cfg)


def test_cli_json_argparse_error_and_storage_error_and_short_write(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    rc_arg = main(["--json", "quota", "--provider", "oops"])
    assert rc_arg == EXIT_INVALID_INPUT
    err_json = json.loads(capsys.readouterr().out)
    assert err_json["error"]["code"] == "INVALID_INPUT"

    # File as state_dir triggers StorageError -> exit 5 with JSON envelope on stateful quota call.
    blocker = tmp_path / "not_a_dir"
    blocker.write_text("x", encoding="utf-8")
    rc_store = main(["--state-dir", str(blocker), "--json", "quota", "--provider", "google"])
    assert rc_store == EXIT_STORAGE_ERROR
    store_json = json.loads(capsys.readouterr().out)
    assert store_json["error"]["code"] == "STORAGE_ERROR"

    # Short write detection on TelemetryLogger.
    logger = TelemetryLogger(tmp_path / "telemetry")
    monkeypatch.setattr(os, "write", lambda _fd, _data: 5)
    with pytest.raises(StorageError, match="Short write"):
        logger.append_attempt(
            AttemptEvent(
                event_id="evt-short",
                recorded_at_utc=datetime(2026, 12, 24, 18, 0, 0, tzinfo=UTC),
                campaign_id="c1",
                task_id="t1",
                attempt_id="a1",
                provider=Provider.GOOGLE,
                model="google/gemini-4-neon",
                kind=TaskKind.IMPLEMENTATION,
                outcome=Outcome.ACCEPTED,
            )
        )
