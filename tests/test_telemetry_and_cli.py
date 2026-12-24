import json
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

import pytest

from legion.cli.main import main
from legion.domain.errors import EXIT_INVALID_INPUT, EXIT_OK, EXIT_QUOTA_UNAVAILABLE, InvalidInputError
from legion.domain.models import AttemptEvent, MeasurementStatus, Outcome, Provider, TaskKind
from legion.telemetry.logger import MAX_RECORD_BYTES, TelemetryLogger, serialize_bounded_record


def test_telemetry_utf8_emoji_truncation_stays_within_byte_ceiling() -> None:
    event = AttemptEvent(
        event_id="evt-emoji-1",
        recorded_at_utc=datetime(2026, 12, 24, 18, 0, 0, tzinfo=UTC),
        campaign_id="camp-1",
        task_id="task-1",
        attempt_id="att-1",
        provider=Provider.GOOGLE,
        model="google/gemini-4-neon",
        kind=TaskKind.IMPLEMENTATION,
        outcome=Outcome.ACCEPTED,
        measurement_status=MeasurementStatus.MEASURED,
        notes="🔥" * 1500,
    )
    encoded = serialize_bounded_record(event.to_record())
    assert len(encoded) <= MAX_RECORD_BYTES
    assert encoded.endswith(b"\n")
    parsed = json.loads(encoded.decode("utf-8"))
    assert parsed["notes"].endswith("...")


def test_telemetry_rejects_oversized_mandatory_fields() -> None:
    event = AttemptEvent(
        event_id="evt-big",
        recorded_at_utc=datetime(2026, 12, 24, 18, 0, 0, tzinfo=UTC),
        campaign_id="c" * 4000,
        task_id="task-1",
        attempt_id="att-1",
        provider=Provider.GOOGLE,
        model="google/gemini-4-neon",
        kind=TaskKind.IMPLEMENTATION,
        outcome=Outcome.ACCEPTED,
    )
    with pytest.raises(InvalidInputError, match="safety limit"):
        serialize_bounded_record(event.to_record())


def test_telemetry_parallel_zero_lock_appends_are_intact(tmp_path: Path) -> None:
    logger = TelemetryLogger(tmp_path / "telemetry")
    now = datetime(2026, 12, 24, 18, 0, 0, tzinfo=UTC)

    def _write_one(idx: int) -> None:
        logger.append_attempt(
            AttemptEvent(
                event_id=f"evt-{idx}",
                recorded_at_utc=now,
                campaign_id="camp-parallel",
                task_id=f"task-{idx % 10}",
                attempt_id=f"att-{idx}",
                provider=Provider.OPENAI if idx % 2 else Provider.GOOGLE,
                model="openai/gpt-6.2-sol" if idx % 2 else "google/gemini-4-neon",
                kind=TaskKind.IMPLEMENTATION,
                outcome=Outcome.ACCEPTED,
                notes=f"worker-{idx} payload",
            )
        )

    with ThreadPoolExecutor(max_workers=16) as pool:
        list(pool.map(_write_one, range(200)))

    lines = logger.attempts_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 200
    seen_ids = {json.loads(line)["event_id"] for line in lines}
    assert len(seen_ids) == 200


def test_cli_record_attempt_and_task(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rc_att = main(
        [
            "--state-dir",
            str(tmp_path),
            "--json",
            "record",
            "--event",
            "attempt",
            "--campaign-id",
            "legion-v1",
            "--task-id",
            "m1-01",
            "--attempt-id",
            "att-1",
            "--provider",
            "google",
            "--model",
            "google/gemini-4-neon",
            "--kind",
            "IMPLEMENTATION",
            "--outcome",
            "ACCEPTED",
            "--input-tokens",
            "12000",
            "--output-tokens",
            "1800",
            "--duration-sec",
            "14.5",
        ]
    )
    assert rc_att == EXIT_OK
    out_att = json.loads(capsys.readouterr().out)
    assert out_att["schema_version"] == 1
    assert out_att["event"] == "attempt"

    rc_task = main(
        [
            "--state-dir",
            str(tmp_path),
            "--json",
            "record",
            "--event",
            "task",
            "--campaign-id",
            "legion-v1",
            "--task-id",
            "m1-02",
            "--kind",
            "ADVERSARIAL_REVIEW",
            "--status",
            "BLOCKED",
        ]
    )
    assert rc_task == EXIT_OK
    out_task = json.loads(capsys.readouterr().out)
    assert out_task["event"] == "task"

    tasks_lines = (tmp_path / "telemetry" / "tasks.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(tasks_lines) == 1
    task_rec = json.loads(tasks_lines[0])
    assert task_rec["final_provider"] is None
    assert task_rec["final_model"] is None


def test_cli_record_missing_attempt_flags_exits_2(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rc = main(
        [
            "--state-dir",
            str(tmp_path),
            "--json",
            "record",
            "--event",
            "attempt",
            "--campaign-id",
            "legion-v1",
            "--task-id",
            "m1-01",
            "--kind",
            "IMPLEMENTATION",
        ]
    )
    assert rc == EXIT_INVALID_INPUT
    err_payload = json.loads(capsys.readouterr().out)
    assert err_payload["error"]["code"] == "INVALID_INPUT"


def test_cli_quota_local_only_and_unavailable_exit_codes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rc_local = main(
        [
            "--state-dir",
            str(tmp_path),
            "--json",
            "quota",
            "--sensitivity",
            "local_only",
        ]
    )
    assert rc_local == EXIT_OK
    local_out = json.loads(capsys.readouterr().out)
    assert local_out["providers"] == {}

    cfg = tmp_path / "bad.toml"
    cfg.write_text(
        '[quota]\nagy_cmd = ["/nonexistent/agy"]\ncodex_cmd = ["/nonexistent/codex"]\n',
        encoding="utf-8",
    )
    rc_unavail = main(
        [
            "--state-dir",
            str(tmp_path),
            "--config",
            str(cfg),
            "--json",
            "quota",
            "--provider",
            "google",
        ]
    )
    assert rc_unavail == EXIT_QUOTA_UNAVAILABLE
    unavail_out = json.loads(capsys.readouterr().out)
    assert unavail_out["providers"]["google"]["status"] == "unavailable"
