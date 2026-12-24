import os
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import pytest

from legion.domain.errors import QuotaParseError, QuotaPollError
from legion.domain.models import QuotaProvider, QuotaStatus
from legion.quota.codex import CodexPoller, parse_codex_ratelimits


def test_parse_codex_ratelimits_pro_secondary_weekly() -> None:
    resp = {
        "id": 2,
        "result": {
            "rateLimits": {
                "limitId": "codex",
                "primary": {"usedPercent": 42, "windowDurationMins": 300, "resetsAt": 1798140000},
                "secondary": {"usedPercent": 24.5, "windowDurationMins": 10080, "resetsAt": 1798729074},
                "planType": "pro",
            }
        },
    }
    now = datetime(2026, 12, 24, 18, 0, 0, tzinfo=UTC)
    snap = parse_codex_ratelimits(resp, poll_started_at_utc=now, polled_at_utc=now)
    assert snap.provider is QuotaProvider.OPENAI
    assert snap.status is QuotaStatus.FRESH
    assert snap.used_wk_bps == 2450
    assert snap.remaining_wk_bps == 7550
    assert snap.used_5h_bps is None
    assert snap.reset_5h_at_utc is None
    assert snap.reset_wk_at_utc == datetime.fromtimestamp(1798729074, tz=UTC)
    assert snap.plan_type == "pro"


def test_parse_codex_ratelimits_prolite_primary_weekly() -> None:
    resp = {
        "id": 2,
        "result": {
            "rateLimits": {
                "limitId": "codex",
                "primary": {"usedPercent": 12, "windowDurationMins": 10080, "resetsAt": 1798729074},
                "secondary": None,
                "planType": "prolite",
            }
        },
    }
    now = datetime(2026, 12, 24, 18, 0, 0, tzinfo=UTC)
    snap = parse_codex_ratelimits(resp, poll_started_at_utc=now, polled_at_utc=now)
    assert snap.used_wk_bps == 1200
    assert snap.used_5h_bps is None
    assert snap.plan_type == "prolite"


def test_parse_codex_ratelimits_fails_closed_when_no_weekly_bucket() -> None:
    resp = {
        "id": 2,
        "result": {
            "rateLimits": {
                "primary": {"usedPercent": 10, "windowDurationMins": 300, "resetsAt": 1798140000},
                "secondary": None,
            }
        },
    }
    now = datetime(2026, 12, 24, 18, 0, 0, tzinfo=UTC)
    with pytest.raises(QuotaParseError):
        parse_codex_ratelimits(resp, poll_started_at_utc=now, polled_at_utc=now)


def test_codex_poller_fragmented_frames_notifications_and_stderr_flood(tmp_path: Path) -> None:
    script = tmp_path / "fake_codex.py"
    script.write_text(
        """
import json, sys, time

# Read initialize
line1 = sys.stdin.readline()
req1 = json.loads(line1)
assert req1["method"] == "initialize"

# Flood stderr (>128 KiB) before responding to verify concurrent stderr draining.
sys.stderr.write("debug log line\\n" * 10000)
sys.stderr.flush()

# Emit an unrelated notification first, then a fragmented response line.
sys.stdout.write(json.dumps({"jsonrpc": "2.0", "method": "server/notice", "params": {"ok": True}}) + "\\n")
sys.stdout.flush()

resp1 = json.dumps({"jsonrpc": "2.0", "id": req1["id"], "result": {"userAgent": "fake"}}) + "\\n"
sys.stdout.write(resp1[:15])
sys.stdout.flush()
time.sleep(0.05)
sys.stdout.write(resp1[15:])
sys.stdout.flush()

# Read initialized notification and rateLimits/read
line2 = sys.stdin.readline()
assert json.loads(line2)["method"] == "initialized"
line3 = sys.stdin.readline()
req2 = json.loads(line3)
assert req2["method"] == "account/rateLimits/read"

rl = {
    "jsonrpc": "2.0",
    "id": req2["id"],
    "result": {
        "rateLimits": {
            "primary": {"usedPercent": 33, "windowDurationMins": 10080, "resetsAt": 1798729074},
            "secondary": None,
            "planType": "prolite",
        }
    },
}
sys.stdout.write(json.dumps(rl) + "\\n")
sys.stdout.flush()

# Keep waiting on stdin (like real codex app-server) until terminated.
sys.stdin.read()
""",
        encoding="utf-8",
    )
    poller = CodexPoller(
        cmd=(sys.executable, str(script)),
        init_timeout_sec=3.0,
        read_timeout_sec=2.0,
    )
    snap = poller.poll(datetime(2026, 12, 24, 18, 0, 0, tzinfo=UTC))
    assert snap.used_wk_bps == 3300
    assert snap.plan_type == "prolite"


@pytest.mark.parametrize("hang_stage", ["initialize", "read"])
def test_codex_poller_timeout_kills_process_group(tmp_path: Path, hang_stage: str) -> None:
    pid_file = tmp_path / f"grandchild_{hang_stage}.pid"
    script = tmp_path / f"hang_codex_{hang_stage}.py"
    script.write_text(
        f"""
import json, subprocess, sys, time
child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
with open({str(pid_file)!r}, "w") as f:
    f.write(str(child.pid))

line1 = sys.stdin.readline()
req1 = json.loads(line1)
if {hang_stage!r} == "initialize":
    time.sleep(60)
sys.stdout.write(json.dumps({{"jsonrpc": "2.0", "id": req1["id"], "result": {{}}}}) + "\\n")
sys.stdout.flush()
sys.stdin.readline()  # initialized
sys.stdin.readline()  # rateLimits/read
time.sleep(60)
""",
        encoding="utf-8",
    )
    poller = CodexPoller(
        cmd=(sys.executable, str(script)),
        init_timeout_sec=0.35,
        read_timeout_sec=0.35,
    )
    with pytest.raises(QuotaPollError, match="timed out"):
        poller.poll(datetime(2026, 12, 24, 18, 0, 0, tzinfo=UTC))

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
