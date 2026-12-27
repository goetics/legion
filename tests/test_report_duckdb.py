import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from legion.cli.main import main
from legion.domain.errors import EXIT_INVALID_INPUT, EXIT_OK
from legion.domain.models import (
    AttemptEvent,
    MeasurementStatus,
    Outcome,
    Provider,
    ProviderQuotaSnapshot,
    QuotaProvider,
    QuotaSnapshotEvent,
    QuotaStatus,
    TaskKind,
)
from legion.telemetry.logger import TelemetryLogger


def test_report_empty_state_dir_returns_zeroed_aggregates(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rc = main(["--state-dir", str(tmp_path), "--json", "report"])
    assert rc == EXIT_OK
    out = json.loads(capsys.readouterr().out)
    assert out["schema_version"] == 1
    assert out["corrupt_records"] == 0
    assert out["by_slice"] == []
    assert out["weekly_burn"] == []


def test_report_two_week_synthetic_e2e_with_corrupt_tail_and_duplicates(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    logger = TelemetryLogger(tmp_path / "telemetry")

    # Two weekly reset intervals: Week 1 resets 2026-12-17T00:00:00Z, Week 2 resets 2026-12-24T00:00:00Z
    w1_reset = datetime(2026, 12, 17, 0, 0, 0, tzinfo=UTC)
    w2_reset = datetime(2026, 12, 24, 0, 0, 0, tzinfo=UTC)

    # Week 1 Google snapshots: starts at 10% (1000 bps), crosses 85% (8600 bps) on Tuesday Dec 15, peaks 90%
    g_w1_snaps = [
        (datetime(2026, 12, 11, 10, 0, 0, tzinfo=UTC), 1000),
        (datetime(2026, 12, 14, 10, 0, 0, tzinfo=UTC), 6000),
        (datetime(2026, 12, 15, 14, 0, 0, tzinfo=UTC), 8600),  # Tuesday -> hits 85% reserve floor
        (datetime(2026, 12, 16, 18, 0, 0, tzinfo=UTC), 9000),
    ]
    # Week 2 Google snapshots: starts at 5% (500 bps), peaks at 45% (4500 bps), never hits 85%
    g_w2_snaps = [
        (datetime(2026, 12, 18, 9, 0, 0, tzinfo=UTC), 500),
        (datetime(2026, 12, 22, 16, 0, 0, tzinfo=UTC), 4500),
    ]
    # Week 2 OpenAI snapshots: 0% -> 20%
    o_w2_snaps = [
        (datetime(2026, 12, 18, 9, 0, 0, tzinfo=UTC), 0),
        (datetime(2026, 12, 22, 16, 0, 0, tzinfo=UTC), 2000),
    ]

    for idx, (ts, bps) in enumerate(g_w1_snaps):
        logger.append_quota_snapshot(
            QuotaSnapshotEvent(
                event_id=f"snap-gw1-{idx}",
                recorded_at_utc=ts,
                snapshot=ProviderQuotaSnapshot(
                    provider=QuotaProvider.GOOGLE,
                    status=QuotaStatus.FRESH,
                    poll_started_at_utc=ts,
                    polled_at_utc=ts,
                    used_5h_bps=1000,
                    reset_5h_at_utc=ts + timedelta(hours=3),
                    used_wk_bps=bps,
                    reset_wk_at_utc=w1_reset,
                ),
            )
        )
    for idx, (ts, bps) in enumerate(g_w2_snaps):
        logger.append_quota_snapshot(
            QuotaSnapshotEvent(
                event_id=f"snap-gw2-{idx}",
                recorded_at_utc=ts,
                snapshot=ProviderQuotaSnapshot(
                    provider=QuotaProvider.GOOGLE,
                    status=QuotaStatus.FRESH,
                    poll_started_at_utc=ts,
                    polled_at_utc=ts,
                    used_5h_bps=500,
                    reset_5h_at_utc=ts + timedelta(hours=3),
                    used_wk_bps=bps,
                    reset_wk_at_utc=w2_reset,
                ),
            )
        )
    for idx, (ts, bps) in enumerate(o_w2_snaps):
        logger.append_quota_snapshot(
            QuotaSnapshotEvent(
                event_id=f"snap-ow2-{idx}",
                recorded_at_utc=ts,
                snapshot=ProviderQuotaSnapshot(
                    provider=QuotaProvider.OPENAI,
                    status=QuotaStatus.FRESH,
                    poll_started_at_utc=ts,
                    polled_at_utc=ts,
                    used_5h_bps=None,
                    reset_5h_at_utc=None,
                    used_wk_bps=bps,
                    reset_wk_at_utc=w2_reset,
                ),
            )
        )

    # Attempts on Google IMPLEMENTATION (2 tasks in Week 1):
    # - task-1: STALL_RETRY then ACCEPTED -> first-pass ACCEPTED (STALL_RETRY excluded from corrections!)
    # - task-2: TEST_FAILURE, REVIEW_REJECTION, ACCEPTED -> NOT first-pass; 2 correction cycles, 0 stalls
    attempts = [
        AttemptEvent(
            event_id="att-1",
            recorded_at_utc=datetime(2026, 12, 12, 10, 0, 0, tzinfo=UTC),
            campaign_id="camp-2w",
            task_id="task-1",
            attempt_id="a1",
            provider=Provider.GOOGLE,
            model="google/gemini-4-helium",
            kind=TaskKind.IMPLEMENTATION,
            outcome=Outcome.STALL_RETRY,
            measurement_status=MeasurementStatus.MEASURED,
        ),
        AttemptEvent(
            event_id="att-2",
            recorded_at_utc=datetime(2026, 12, 12, 10, 5, 0, tzinfo=UTC),
            campaign_id="camp-2w",
            task_id="task-1",
            attempt_id="a2",
            provider=Provider.GOOGLE,
            model="google/gemini-4-helium",
            kind=TaskKind.IMPLEMENTATION,
            outcome=Outcome.ACCEPTED,
            measurement_status=MeasurementStatus.MEASURED,
        ),
        # Duplicate event_id="att-2" MUST be deduplicated.
        AttemptEvent(
            event_id="att-2",
            recorded_at_utc=datetime(2026, 12, 12, 10, 5, 0, tzinfo=UTC),
            campaign_id="camp-2w",
            task_id="task-1",
            attempt_id="a2",
            provider=Provider.GOOGLE,
            model="google/gemini-4-helium",
            kind=TaskKind.IMPLEMENTATION,
            outcome=Outcome.ACCEPTED,
            measurement_status=MeasurementStatus.MEASURED,
        ),
        AttemptEvent(
            event_id="att-3",
            recorded_at_utc=datetime(2026, 12, 14, 12, 0, 0, tzinfo=UTC),
            campaign_id="camp-2w",
            task_id="task-2",
            attempt_id="a1",
            provider=Provider.GOOGLE,
            model="google/gemini-4-helium",
            kind=TaskKind.IMPLEMENTATION,
            outcome=Outcome.TEST_FAILURE,
        ),
        AttemptEvent(
            event_id="att-4",
            recorded_at_utc=datetime(2026, 12, 14, 12, 10, 0, tzinfo=UTC),
            campaign_id="camp-2w",
            task_id="task-2",
            attempt_id="a2",
            provider=Provider.GOOGLE,
            model="google/gemini-4-helium",
            kind=TaskKind.IMPLEMENTATION,
            outcome=Outcome.REVIEW_REJECTION,
        ),
        AttemptEvent(
            event_id="att-5",
            recorded_at_utc=datetime(2026, 12, 14, 12, 20, 0, tzinfo=UTC),
            campaign_id="camp-2w",
            task_id="task-2",
            attempt_id="a3",
            provider=Provider.GOOGLE,
            model="google/gemini-4-helium",
            kind=TaskKind.IMPLEMENTATION,
            outcome=Outcome.ACCEPTED,
        ),
        # OpenAI Week 2 ADVERSARIAL_REVIEW: 1 task accepted first-pass
        AttemptEvent(
            event_id="att-6",
            recorded_at_utc=datetime(2026, 12, 20, 15, 0, 0, tzinfo=UTC),
            campaign_id="camp-2w",
            task_id="task-3",
            attempt_id="a1",
            provider=Provider.OPENAI,
            model="openai/gpt-6.3-astra",
            kind=TaskKind.ADVERSARIAL_REVIEW,
            outcome=Outcome.ACCEPTED,
        ),
    ]
    for ev in attempts:
        logger.append_attempt(ev)

    # Inject a simulated crash-truncated tail line in attempts.jsonl.
    with logger.attempts_path.open("ab") as fh:
        fh.write(b'{"event_id":"corrupt-tail","provider":"goo\n')

    rc = main(["--state-dir", str(tmp_path), "--json", "report"])
    assert rc == EXIT_OK
    out = json.loads(capsys.readouterr().out)

    assert out["corrupt_records"] == 1

    slices = {(s["provider"], s["model"], s["kind"]): s for s in out["by_slice"]}
    g_impl = slices[("google", "google/gemini-4-helium", "IMPLEMENTATION")]
    assert g_impl["total_tasks"] == 2
    assert g_impl["accepted_tasks"] == 2
    assert g_impl["first_pass_acceptance_rate"] == 0.5
    assert g_impl["avg_correction_cycles"] == 1.0  # (0 + 2) / 2
    assert g_impl["avg_stall_retries"] == 0.5  # (1 + 0) / 2
    assert g_impl["outcome_counts"] == {
        "ACCEPTED": 2,
        "REVIEW_REJECTION": 1,
        "STALL_RETRY": 1,
        "TEST_FAILURE": 1,
    }

    burns = {(w["provider"], w["reset_wk_at"]): w for w in out["weekly_burn"]}
    g_w1 = burns[("google", "2026-12-17T00:00:00Z")]
    assert g_w1["peak_used_wk_pct"] == 0.9
    assert g_w1["observed_burn_wk_pct"] == 0.8  # 90% - 10%
    assert g_w1["reserve_floor_hit_day"] == "Tuesday"
    assert g_w1["accepted_tasks"] == 2
    assert g_w1["wk_pct_per_accepted_task"] == 0.4  # 0.8 / 2

    g_w2 = burns[("google", "2026-12-24T00:00:00Z")]
    assert g_w2["reserve_floor_hit_day"] is None
    assert g_w2["accepted_tasks"] == 0
    assert g_w2["wk_pct_per_accepted_task"] is None

    o_w2 = burns[("openai", "2026-12-24T00:00:00Z")]
    assert o_w2["peak_used_wk_pct"] == 0.2
    assert o_w2["accepted_tasks"] == 1
    assert o_w2["wk_pct_per_accepted_task"] == 0.2

    # Text rendering smoke test + invalid window exit 2.
    rc_txt = main(["--state-dir", str(tmp_path), "report", "--provider", "google"])
    assert rc_txt == EXIT_OK
    txt = capsys.readouterr().out
    assert "Legion Telemetry Report" in txt
    assert "Tuesday" in txt

    rc_bad = main(
        [
            "--state-dir",
            str(tmp_path),
            "--json",
            "report",
            "--since",
            "2026-12-24T00:00:00Z",
            "--until",
            "2026-12-20T00:00:00Z",
        ]
    )
    assert rc_bad == EXIT_INVALID_INPUT
    assert json.loads(capsys.readouterr().out)["error"]["code"] == "INVALID_INPUT"


def test_report_m3_review_regressions(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    logger = TelemetryLogger(tmp_path / "telemetry")

    # 1. DST boundary: 2026-10-28T23:30Z must NOT be double-counted across consecutive 168h resets.
    r1 = datetime(2026, 10, 29, 0, 0, 0, tzinfo=UTC)
    r2 = datetime(2026, 11, 5, 0, 0, 0, tzinfo=UTC)
    for idx, (ts, bps, rst) in enumerate(
        [
            (datetime(2026, 10, 23, 0, 0, 0, tzinfo=UTC), 1000, r1),
            (datetime(2026, 10, 28, 12, 0, 0, tzinfo=UTC), 5000, r1),
            (datetime(2026, 10, 30, 0, 0, 0, tzinfo=UTC), 1000, r2),
            (datetime(2026, 11, 4, 0, 0, 0, tzinfo=UTC), 3000, r2),
        ]
    ):
        logger.append_quota_snapshot(
            QuotaSnapshotEvent(
                event_id=f"dst-s-{idx}",
                recorded_at_utc=ts,
                snapshot=ProviderQuotaSnapshot(
                    provider=QuotaProvider.GOOGLE,
                    status=QuotaStatus.FRESH,
                    poll_started_at_utc=ts,
                    polled_at_utc=ts,
                    used_5h_bps=500,
                    reset_5h_at_utc=None,
                    used_wk_bps=bps,
                    reset_wk_at_utc=rst,
                ),
            )
        )

    # 2. Failed/degraded snapshot carrying stale 9000 bps AFTER reset must be excluded.
    logger.append_quota_snapshot(
        QuotaSnapshotEvent(
            event_id="degraded-after-reset",
            recorded_at_utc=datetime(2026, 10, 29, 1, 0, 0, tzinfo=UTC),
            snapshot=ProviderQuotaSnapshot(
                provider=QuotaProvider.GOOGLE,
                status=QuotaStatus.DEGRADED,
                poll_started_at_utc=datetime(2026, 10, 28, 23, 0, 0, tzinfo=UTC),
                polled_at_utc=datetime(2026, 10, 28, 23, 0, 0, tzinfo=UTC),
                used_5h_bps=500,
                reset_5h_at_utc=None,
                used_wk_bps=9000,
                reset_wk_at_utc=r2,
                stale=True,
                error="timeout",
            ),
        )
    )

    # 3. Single snapshot on OpenAI -> observed_burn_wk_pct and wk_pct_per_accepted_task are None.
    logger.append_quota_snapshot(
        QuotaSnapshotEvent(
            event_id="single-openai",
            recorded_at_utc=datetime(2026, 10, 28, 12, 0, 0, tzinfo=UTC),
            snapshot=ProviderQuotaSnapshot(
                provider=QuotaProvider.OPENAI,
                status=QuotaStatus.FRESH,
                poll_started_at_utc=datetime(2026, 10, 28, 12, 0, 0, tzinfo=UTC),
                polled_at_utc=datetime(2026, 10, 28, 12, 0, 0, tzinfo=UTC),
                used_5h_bps=None,
                reset_5h_at_utc=None,
                used_wk_bps=8600,
                reset_wk_at_utc=r1,
            ),
        )
    )

    # 4. Two tasks with pipe-character collision ("a|b","c") and ("a","b|c") + window-history test
    #    + stall-only task excluded from first-pass denominator.
    for ev in (
        AttemptEvent(
            event_id="pipe-1",
            recorded_at_utc=datetime(2026, 10, 28, 23, 30, 0, tzinfo=UTC),
            campaign_id="a|b",
            task_id="c",
            attempt_id="a1",
            provider=Provider.GOOGLE,
            model="google/gemini-4-helium",
            kind=TaskKind.IMPLEMENTATION,
            outcome=Outcome.ACCEPTED,
        ),
        AttemptEvent(
            event_id="pipe-2",
            recorded_at_utc=datetime(2026, 10, 28, 23, 31, 0, tzinfo=UTC),
            campaign_id="a",
            task_id="b|c",
            attempt_id="a1",
            provider=Provider.GOOGLE,
            model="google/gemini-4-helium",
            kind=TaskKind.IMPLEMENTATION,
            outcome=Outcome.TEST_FAILURE,
        ),
        AttemptEvent(
            event_id="pipe-3",
            recorded_at_utc=datetime(2026, 10, 28, 23, 35, 0, tzinfo=UTC),
            campaign_id="a",
            task_id="b|c",
            attempt_id="a2",
            provider=Provider.GOOGLE,
            model="google/gemini-4-helium",
            kind=TaskKind.IMPLEMENTATION,
            outcome=Outcome.ACCEPTED,
        ),
        AttemptEvent(
            event_id="stall-only-1",
            recorded_at_utc=datetime(2026, 10, 28, 23, 40, 0, tzinfo=UTC),
            campaign_id="a",
            task_id="stall-task",
            attempt_id="a1",
            provider=Provider.GOOGLE,
            model="google/gemini-4-helium",
            kind=TaskKind.IMPLEMENTATION,
            outcome=Outcome.STALL_RETRY,
        ),
    ):
        logger.append_attempt(ev)

    # 5. Malformed partial JSON object (missing required fields) must count as corrupt, not phantom slice.
    with logger.attempts_path.open("ab") as fh:
        fh.write(b'{"event_id":"phantom","recorded_at_utc":"2026-10-28T23:00:00Z"}\n')

    # Window starting at 23:34Z (after pipe-2 failure) must still see pipe-2's prior failure!
    rc = main(
        [
            "--state-dir",
            str(tmp_path),
            "--json",
            "report",
            "--since",
            "2026-10-28T23:34:00Z",
        ]
    )
    assert rc == EXIT_OK
    out_win = json.loads(capsys.readouterr().out)
    assert out_win["corrupt_records"] == 1
    g_slice = out_win["by_slice"][0]
    assert g_slice["total_tasks"] == 2  # ("a","b|c") + ("a","stall-task")
    # stall-only task excluded from denominator; ("a","b|c") had prior TEST_FAILURE -> 0.0!
    assert g_slice["first_pass_acceptance_rate"] == 0.0
    assert g_slice["avg_correction_cycles"] == 0.5

    # Full report checks DST non-double-count, single-snapshot None burn, and no degraded floor hit.
    rc_all = main(["--state-dir", str(tmp_path), "--json", "report"])
    assert rc_all == EXIT_OK
    out_all = json.loads(capsys.readouterr().out)
    burns = {(w["provider"], w["reset_wk_at"]): w for w in out_all["weekly_burn"]}
    assert burns[("google", "2026-10-29T00:00:00Z")]["accepted_tasks"] == 2
    assert burns[("google", "2026-11-05T00:00:00Z")]["accepted_tasks"] == 0
    assert burns[("google", "2026-11-05T00:00:00Z")]["reserve_floor_hit_day"] is None
    assert burns[("openai", "2026-10-29T00:00:00Z")]["observed_burn_wk_pct"] is None
    assert burns[("openai", "2026-10-29T00:00:00Z")]["wk_pct_per_accepted_task"] is None

    # 6. Oversized relative --since exits 2 cleanly with JSON envelope.
    rc_ovf = main(["--state-dir", str(tmp_path), "--json", "report", "--since", "1000000d"])
    assert rc_ovf == EXIT_INVALID_INPUT
    assert json.loads(capsys.readouterr().out)["error"]["code"] == "INVALID_INPUT"

    # 7. Read-only state directory succeeds for `legion report` (lazy CoordStore).
    ro_dir = tmp_path / "readonly_state"
    ro_dir.mkdir()
    ro_dir.chmod(0o555)
    try:
        rc_ro = main(["--state-dir", str(ro_dir), "--json", "report"])
        assert rc_ro == EXIT_OK
        assert json.loads(capsys.readouterr().out)["by_slice"] == []
    finally:
        ro_dir.chmod(0o755)


def test_report_token_burn_share_and_cache_rollups(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    logger = TelemetryLogger(tmp_path / "telemetry")
    t0 = datetime(2026, 12, 20, 10, 0, 0, tzinfo=UTC)

    # Slice A (google IMPLEMENTATION): 1 failed attempt + 1 accepted attempt = 10,000 total tokens,
    # 4,000 cached / 8,000 input -> 50% cache hit rate, 10,000 tokens/accepted task, 80% burn share.
    for ev in (
        AttemptEvent(
            event_id="tok-1",
            recorded_at_utc=t0,
            campaign_id="camp-burn",
            task_id="slice-1",
            attempt_id="a1",
            provider=Provider.GOOGLE,
            model="google/gemini-4-neon",
            kind=TaskKind.IMPLEMENTATION,
            outcome=Outcome.TEST_FAILURE,
            measurement_status=MeasurementStatus.MEASURED,
            input_tokens=4000,
            cached_input_tokens=1000,
            output_tokens=1000,
            reasoning_tokens=300,
            total_tokens=5000,
            duration_sec=20.0,
            cost_usd=0.0,
        ),
        AttemptEvent(
            event_id="tok-2",
            recorded_at_utc=t0 + timedelta(minutes=2),
            campaign_id="camp-burn",
            task_id="slice-1",
            attempt_id="a2",
            provider=Provider.GOOGLE,
            model="google/gemini-4-neon",
            kind=TaskKind.IMPLEMENTATION,
            outcome=Outcome.ACCEPTED,
            measurement_status=MeasurementStatus.MEASURED,
            input_tokens=4000,
            cached_input_tokens=3000,
            output_tokens=1000,
            reasoning_tokens=200,
            total_tokens=5000,
            duration_sec=10.0,
            cost_usd=0.0,
        ),
        # Slice B (openai CODE_REVIEW): 1 accepted attempt = 2,500 total tokens (20% burn share).
        AttemptEvent(
            event_id="tok-3",
            recorded_at_utc=t0 + timedelta(minutes=5),
            campaign_id="camp-burn",
            task_id="slice-1-rev",
            attempt_id="a1",
            provider=Provider.OPENAI,
            model="openai/gpt-6.2-sol",
            kind=TaskKind.CODE_REVIEW,
            outcome=Outcome.ACCEPTED,
            measurement_status=MeasurementStatus.MEASURED,
            input_tokens=2000,
            cached_input_tokens=1500,
            output_tokens=500,
            reasoning_tokens=100,
            total_tokens=2500,
            duration_sec=12.0,
            cost_usd=0.015,
        ),
    ):
        logger.append_attempt(ev)

    assert main(["--state-dir", str(tmp_path), "--json", "report"]) == EXIT_OK
    out = json.loads(capsys.readouterr().out)
    assert out["total_tokens"] == 12500
    assert out["total_cost_usd"] == 0.015

    slices = {(s["provider"], s["kind"]): s for s in out["by_slice"]}
    g = slices[("google", "IMPLEMENTATION")]
    assert g["measured_attempts"] == 2
    assert g["input_tokens"] == 8000
    assert g["cached_input_tokens"] == 4000
    assert g["output_tokens"] == 2000
    assert g["reasoning_tokens"] == 500
    assert g["total_tokens"] == 10000
    assert g["tokens_per_accepted_task"] == 10000.0
    assert g["cache_hit_rate"] == 0.5
    assert g["share_of_total_tokens"] == 0.8
    assert g["avg_duration_sec"] == 15.0

    o = slices[("openai", "CODE_REVIEW")]
    assert o["total_tokens"] == 2500
    assert o["tokens_per_accepted_task"] == 2500.0
    assert o["cache_hit_rate"] == 0.75
    assert o["share_of_total_tokens"] == 0.2
    assert o["total_cost_usd"] == 0.015

    assert main(["--state-dir", str(tmp_path), "report"]) == EXIT_OK
    txt = capsys.readouterr().out
    assert "tokens=12,500" in txt
    assert "share=80.0%" in txt
    assert "cache=50.0%" in txt
