import json
import os
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import pytest

from legion.domain.errors import QuotaParseError, QuotaPollError
from legion.domain.models import QuotaProvider, QuotaStatus
from legion.quota.agy import AgyPoller, parse_agy_usage

_SAMPLE_AGY_JSON = json.dumps(
    {
        "status": "SUCCESS",
        "command": {
            "name": "usage",
            "data": {
                "groups": [
                    {
                        "name": "Gemini Models",
                        "buckets": [
                            {
                                "id": "gemini-weekly",
                                "window": "weekly",
                                "remaining_fraction": 0.5066,
                                "reset_time": "2026-12-29T17:46:47Z",
                            },
                            {
                                "id": "gemini-5h",
                                "window": "5h",
                                "remaining_fraction": 0.9447,
                                "reset_time": "2026-12-24T19:42:19Z",
                            },
                        ],
                    },
                    {
                        "name": "Claude and GPT models",
                        "buckets": [
                            {"id": "3p-weekly", "window": "weekly", "remaining_fraction": 0.83},
                            {"id": "3p-5h", "window": "5h", "remaining_fraction": 1},
                        ],
                    },
                ]
            },
        },
    }
)


def test_parse_agy_usage_valid() -> None:
    started = datetime(2026, 12, 24, 18, 0, 0, tzinfo=UTC)
    polled = datetime(2026, 12, 24, 18, 0, 1, tzinfo=UTC)
    snap = parse_agy_usage(_SAMPLE_AGY_JSON, poll_started_at_utc=started, polled_at_utc=polled)

    assert snap.provider is QuotaProvider.GOOGLE
    assert snap.status is QuotaStatus.FRESH
    assert snap.used_wk_bps == 4934
    assert snap.remaining_wk_bps == 5066
    assert snap.used_5h_bps == 553
    assert snap.reset_wk_at_utc == datetime(2026, 12, 29, 17, 46, 47, tzinfo=UTC)
    assert snap.reset_5h_at_utc == datetime(2026, 12, 24, 19, 42, 19, tzinfo=UTC)


def test_parse_agy_usage_missing_reset_when_full() -> None:
    payload = json.dumps(
        {
            "status": "SUCCESS",
            "command": {
                "data": {
                    "groups": [
                        {
                            "name": "Gemini Models",
                            "buckets": [
                                {"id": "gemini-weekly", "window": "weekly", "remaining_fraction": 1},
                                {"id": "gemini-5h", "window": "5h", "remaining_fraction": 1},
                            ],
                        }
                    ]
                }
            },
        }
    )
    now = datetime(2026, 12, 24, 18, 0, 0, tzinfo=UTC)
    snap = parse_agy_usage(payload, poll_started_at_utc=now, polled_at_utc=now)
    assert snap.used_wk_bps == 0
    assert snap.used_5h_bps == 0
    assert snap.reset_wk_at_utc is None
    assert snap.reset_5h_at_utc is None


@pytest.mark.parametrize(
    "bad_stdout",
    [
        "not json",
        json.dumps({"status": "ERROR"}),
        json.dumps({"status": "SUCCESS", "command": {"data": {"groups": []}}}),
        json.dumps(
            {
                "status": "SUCCESS",
                "command": {
                    "data": {
                        "groups": [
                            {
                                "name": "Gemini Models",
                                "buckets": [
                                    {"id": "gemini-weekly", "window": "weekly", "remaining_fraction": 1.5},
                                    {"id": "gemini-5h", "window": "5h", "remaining_fraction": 0.5},
                                ],
                            }
                        ]
                    }
                },
            }
        ),
    ],
)
def test_parse_agy_usage_rejects_malformed(bad_stdout: str) -> None:
    now = datetime(2026, 12, 24, 18, 0, 0, tzinfo=UTC)
    with pytest.raises(QuotaParseError):
        parse_agy_usage(bad_stdout, poll_started_at_utc=now, polled_at_utc=now)


def test_agy_poller_nonzero_exit(tmp_path: Path) -> None:
    script = tmp_path / "fake_agy.py"
    script.write_text("import sys; sys.stderr.write('auth failed\\n'); sys.exit(1)\n", encoding="utf-8")
    poller = AgyPoller(cmd=(sys.executable, str(script)), timeout_sec=2.0)
    with pytest.raises(QuotaPollError, match="exited with code 1"):
        poller.poll(datetime(2026, 12, 24, 18, 0, 0, tzinfo=UTC))


def test_agy_poller_timeout_kills_process_group(tmp_path: Path) -> None:
    pid_file = tmp_path / "grandchild.pid"
    script = tmp_path / "hang_agy.py"
    script.write_text(
        f"""
import subprocess, sys, time
child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
with open({str(pid_file)!r}, "w") as f:
    f.write(str(child.pid))
time.sleep(60)
""",
        encoding="utf-8",
    )
    poller = AgyPoller(cmd=(sys.executable, str(script)), timeout_sec=0.4)
    with pytest.raises(QuotaPollError, match="timed out"):
        poller.poll(datetime(2026, 12, 24, 18, 0, 0, tzinfo=UTC))

    # Wait briefly for kernel tear-down; in container sandboxes reparented killed
    # grandchildren may remain in zombie ('Z') state until PID 1 exits.
    assert pid_file.is_file()
    grandchild_pid = int(pid_file.read_text(encoding="utf-8").strip())
    deadline = time.monotonic() + 1.0
    dead = False
    while time.monotonic() < deadline:
        try:
            os.kill(grandchild_pid, 0)
        except ProcessLookupError:
            dead = True
            break
        stat_path = Path(f"/proc/{grandchild_pid}/stat")
        if not stat_path.exists() or ") Z " in stat_path.read_text(encoding="utf-8"):
            dead = True
            break
        time.sleep(0.05)
    assert dead, f"Grandchild process {grandchild_pid} still alive after timeout"
