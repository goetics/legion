"""Offline tests for native worker runner shims (`legion run`)."""

from __future__ import annotations

import json
import os
import stat
import subprocess
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from legion.cli.main import main
from legion.config import LegionConfig
from legion.domain.errors import EXIT_BINARY_NOT_FOUND, EXIT_OK
from legion.domain.models import (
    AssuranceTier,
    AttemptEvent,
    ModelResolution,
    Outcome,
    Provider,
    ProviderQuotaSnapshot,
    QuotaProvider,
    QuotaStatus,
    RouteRequest,
    Sensitivity,
    TaskKind,
)
from legion.runners import CONTAINMENT_TRAILER, discover_shims, run_shim
from legion.state.store import CoordStore
from legion.telemetry.logger import TelemetryLogger
from legion.wt import diff_wt


def _git(cwd: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(cwd), *args],
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def _init_repo(root: Path) -> Path:
    repo = root / "runner-repo"
    repo.mkdir(parents=True, exist_ok=True)
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "user.name", "Test User")
    (repo / "README.md").write_text("base\n", encoding="utf-8")
    _git(repo, "add", "README.md")
    _git(repo, "commit", "-m", "init")
    return repo


def _install_fake_cli(bin_dir: Path, name: str, body: str) -> Path:
    script = bin_dir / name
    script.write_text("#!/usr/bin/env bash\nset -euo pipefail\n" + body, encoding="utf-8")
    script.chmod(script.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return script


class _StaticClock:
    def __init__(self, now: datetime) -> None:
        self._now = now

    def now_utc(self) -> datetime:
        return self._now

    def monotonic(self) -> float:
        return 100.0


@pytest.mark.parametrize(
    ("harness", "binary", "expected_flag", "expected_env_key"),
    [
        ("prime", "prime-agent", "--autonomous", "RLM_MAX_DEPTH"),
        ("codex", "codex", "exec", "GEMINI_CODEX_WORKER"),
        ("claude", "claude", "--print", "LEGION_WORKER_ACTIVE"),
        ("omp", "omp", "--no-pty", "LEGION_WORKER_ACTIVE"),
    ],
)
def test_runner_shims_argv_env_prompt_stdin_and_log(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    harness: str,
    binary: str,
    expected_flag: str,
    expected_env_key: str,
) -> None:
    repo = _init_repo(tmp_path)
    state_dir = tmp_path / "state"
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    capture_file = tmp_path / f"{harness}-capture.json"

    _install_fake_cli(
        fake_bin,
        binary,
        f"""
if [[ "${{1:-}}" == "--version" ]]; then
  echo "{binary} 9.9.9"
  exit 0
fi
python3 - <<'PY' "$@"
import json, os, sys
stdin_is_tty = sys.stdin.isatty()
stdin_data = sys.stdin.read()
payload = {{
    "argv": sys.argv[1:],
    "cwd": os.getcwd(),
    "WT_STAMP": os.environ.get("WT_STAMP"),
    "WT_PORT": os.environ.get("WT_PORT"),
    "RLM_MAX_DEPTH": os.environ.get("RLM_MAX_DEPTH"),
    "GEMINI_CODEX_WORKER": os.environ.get("GEMINI_CODEX_WORKER"),
    "LEGION_WORKER_ACTIVE": os.environ.get("LEGION_WORKER_ACTIVE"),
    "stdin_is_tty": stdin_is_tty,
    "stdin_data": stdin_data,
}}
with open({str(capture_file)!r}, "w", encoding="utf-8") as fh:
    json.dump(payload, fh)
print("worker-stdout-marker")
print("worker-stderr-marker", file=sys.stderr)
PY
""",
    )
    monkeypatch.setenv("PATH", f"{fake_bin}:{os.environ.get('PATH', '')}")

    res = run_shim(
        prompt="Implement feature X",
        harness=harness,
        stamp=f"st-{harness}",
        gate_cmd="true" if harness == "prime" else None,
        no_sync=True,
        cwd=repo,
        state_dir=state_dir,
    )

    assert res.exit_code == 0
    assert res.worker_exit_code == 0
    assert Path(res.wt_dir).is_dir()
    assert Path(res.log_path).is_file()
    assert not Path(res.log_path).is_relative_to(Path(res.wt_dir))

    log_text = Path(res.log_path).read_text(encoding="utf-8")
    assert "worker-stdout-marker" in log_text
    assert "worker-stderr-marker" in log_text

    captured = json.loads(capture_file.read_text(encoding="utf-8"))
    assert expected_flag in captured["argv"]
    assert captured["argv"][-1].startswith("Implement feature X")
    assert CONTAINMENT_TRAILER in captured["argv"][-1]
    assert captured["WT_STAMP"] == f"st-{harness}"
    assert captured["WT_PORT"] is not None
    assert captured[expected_env_key] is not None
    assert captured["stdin_is_tty"] is False
    assert captured["stdin_data"] == ""
    if harness == "prime":
        assert captured["RLM_MAX_DEPTH"] == "0"
        assert "--autonomous-gate" in captured["argv"]
        assert res.gate_passed is True
        assert res.gate_exit_code == 0


def test_runner_missing_binary_exits_127(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    repo = _init_repo(tmp_path)
    empty_bin = tmp_path / "empty-bin"
    empty_bin.mkdir()
    monkeypatch.setenv("PATH", str(empty_bin))
    monkeypatch.chdir(repo)

    rc = main(
        [
            "--state-dir",
            str(tmp_path / "state"),
            "run",
            "--harness",
            "prime",
            "--prompt",
            "hello",
            "--no-sync",
        ]
    )
    assert rc == EXIT_BINARY_NOT_FOUND
    assert "prime-agent" in capsys.readouterr().err


def test_runner_outer_gate_pass_fail_and_timeout_preserves_wt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = _init_repo(tmp_path)
    state_dir = tmp_path / "state"
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()

    _install_fake_cli(
        fake_bin,
        "codex",
        """
if [[ "${1:-}" == "--version" ]]; then
  echo "codex 1.0"
  exit 0
fi
printf 'generated=1\n' > generated.txt
if [[ "$*" == *"SLEEP_FOREVER"* ]]; then
  sleep 60 &
  wait
fi
echo "codex done"
""",
    )
    monkeypatch.setenv("PATH", f"{fake_bin}:{os.environ.get('PATH', '')}")

    # 1. Outer gate pass
    ok_res = run_shim(
        prompt="write file",
        harness="codex",
        stamp="gate-ok",
        gate_cmd='test -f generated.txt && test -n "$WT_PORT"',
        no_sync=True,
        cwd=repo,
        state_dir=state_dir,
    )
    assert ok_res.exit_code == 0
    assert ok_res.gate_passed is True
    assert ok_res.gate_exit_code == 0
    assert b"generated.txt" in diff_wt("gate-ok", cwd=repo)

    # 2. Outer gate failure propagates non-zero exit code
    fail_res = run_shim(
        prompt="write file",
        harness="codex",
        stamp="gate-fail",
        gate_cmd="echo 'gate boom' >&2; exit 42",
        no_sync=True,
        cwd=repo,
        state_dir=state_dir,
    )
    assert fail_res.worker_exit_code == 0
    assert fail_res.gate_passed is False
    assert fail_res.gate_exit_code == 42
    assert fail_res.exit_code == 42
    assert "gate boom" in Path(fail_res.log_path).read_text(encoding="utf-8")

    # 3. Timeout kills process group + preserves worktree for diff inspection
    t0 = time.monotonic()
    to_res = run_shim(
        prompt="SLEEP_FOREVER",
        harness="codex",
        stamp="timeout-1",
        timeout_sec=0.35,
        no_sync=True,
        cwd=repo,
        state_dir=state_dir,
    )
    elapsed = time.monotonic() - t0
    assert to_res.timed_out is True
    assert to_res.exit_code == 124
    assert elapsed < 4.0
    assert Path(to_res.wt_dir).is_dir()
    assert b"generated.txt" in diff_wt("timeout-1", cwd=repo)


def test_runner_lease_linkage_jsonl_mixed_report_and_shims_discovery(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    repo = _init_repo(tmp_path)
    state_dir = tmp_path / "state"
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()

    _install_fake_cli(
        fake_bin,
        "codex",
        """
if [[ "${1:-}" == "--version" ]]; then
  echo "codex-cli 0.180.0"
  exit 0
fi
echo "ran with lease=$WT_LEASE_ID"
""",
    )
    monkeypatch.setenv("PATH", f"{fake_bin}:{os.environ.get('PATH', '')}")

    # Seed legacy attempt telemetry + active OpenAI lease in SQLite
    now = datetime.now(UTC)
    clock = _StaticClock(now)
    store = CoordStore(state_dir / "state" / "coord.sqlite3")
    store.record_poll_success(
        ProviderQuotaSnapshot(
            provider=QuotaProvider.OPENAI,
            status=QuotaStatus.FRESH,
            poll_started_at_utc=now - timedelta(seconds=2),
            polled_at_utc=now - timedelta(seconds=1),
            used_5h_bps=1000,
            reset_5h_at_utc=now + timedelta(hours=4),
            used_wk_bps=1500,
            reset_wk_at_utc=now + timedelta(days=4),
        ),
        accounting_lag_sec=30,
    )
    _, lease, _, _, _ = store.admit_route_atomically(
        request=RouteRequest(
            campaign_id="camp-run",
            task_id="t-run",
            attempt_id="a-run",
            kind=TaskKind.IMPLEMENTATION,
            sensitivity=Sensitivity.IN_HOUSE,
            assurance_tier=AssuranceTier.STANDARD,
        ),
        est_tokens=40_000,
        req_5h_bps=100,
        req_wk_bps=50,
        clock=clock,
        resolutions={
            QuotaProvider.GOOGLE: ModelResolution(
                role="legion_inhouse_worker",
                provider=Provider.GOOGLE,
                model="google/gemini-4-helium",
                harness_alias="Gemini Helium (Medium)",
                effort="medium",
                catalog_revision="test",
            ),
            QuotaProvider.OPENAI: ModelResolution(
                role="legion_inhouse_worker",
                provider=Provider.OPENAI,
                model="openai/gpt-6.2-sol",
                harness_alias="gpt-6.2-sol",
                effort="medium",
                catalog_revision="test",
            ),
        },
        excluded={QuotaProvider.GOOGLE: ("TEST_EXCLUDED",)},
        config=LegionConfig(),
    )
    assert lease is not None

    logger = TelemetryLogger(state_dir / "telemetry")
    logger.append_attempt(
        AttemptEvent(
            event_id="legacy-att-1",
            recorded_at_utc=now,
            campaign_id="camp-run",
            task_id="t-legacy",
            attempt_id="a-1",
            provider=Provider.OPENAI,
            model="openai/gpt-6.2-sol",
            kind=TaskKind.IMPLEMENTATION,
            outcome=Outcome.ACCEPTED,
            total_tokens=1000,
        )
    )

    # Omit --harness so it resolves from --lease-id (openai -> codex, model -> openai/gpt-6.2-sol)
    monkeypatch.chdir(repo)
    rc = main(
        [
            "--state-dir",
            str(state_dir),
            "--json",
            "run",
            "--lease-id",
            lease.lease_id,
            "--stamp",
            "leased-run",
            "--prompt",
            "do work",
            "--gate",
            "true",
            "--no-sync",
        ]
    )
    assert rc == EXIT_OK
    run_out = json.loads(capsys.readouterr().out)
    assert run_out["harness"] == "codex"
    assert run_out["model"] == "openai/gpt-6.2-sol"
    assert run_out["lease_id"] == lease.lease_id
    assert run_out["gate_passed"] is True

    # SQLite runner_runs recorded and linked to lease
    rows = store.list_runner_runs(lease_id=lease.lease_id)
    assert len(rows) == 1
    assert rows[0]["harness"] == "codex"
    assert rows[0]["stamp"] == "leased-run"

    # run.complete JSONL emitted
    runs_log = state_dir / "telemetry" / "runs.jsonl"
    assert runs_log.is_file()
    run_events = [
        json.loads(line) for line in runs_log.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    assert len(run_events) == 1
    assert run_events[0]["event"] == "run.complete"
    assert run_events[0]["harness"] == "codex"

    # legion report queries mixed legacy attempts + wt.* + run.complete cleanly
    rc_rep = main(["--state-dir", str(state_dir), "--json", "report"])
    assert rc_rep == EXIT_OK
    rep = json.loads(capsys.readouterr().out)
    assert rep["corrupt_records"] == 0
    assert len(rep["by_slice"]) == 1
    assert rep["worktrees"]["creates"] == 1
    assert rep["runs"]["total_runs"] == 1
    assert rep["runs"]["gate_passed"] == 1
    assert rep["runs"]["by_harness"] == {"codex": 1}

    # shims discovery
    shims = discover_shims()
    by_name = {s.harness: s for s in shims}
    assert by_name["codex"].available is True
    assert by_name["codex"].version == "codex-cli 0.180.0"
    rc_shims = main(["--json", "run", "shims"])
    assert rc_shims == EXIT_OK
    shims_payload = json.loads(capsys.readouterr().out)
    assert len(shims_payload["shims"]) == 4


def test_run_cli_respects_wt_base_dir_from_config(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    repo = _init_repo(tmp_path)
    state_dir = tmp_path / "state"
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    _install_fake_cli(fake_bin, "codex", "cat >/dev/null\necho ok\n")
    monkeypatch.setenv("PATH", f"{fake_bin}:{os.environ.get('PATH', '')}")

    custom_wt_base = tmp_path / "custom-wt"
    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text(f'[wt]\nbase_dir = "{custom_wt_base}"\n', encoding="utf-8")

    monkeypatch.chdir(repo)
    rc = main(
        [
            "--config",
            str(cfg_path),
            "--state-dir",
            str(state_dir),
            "--json",
            "run",
            "--harness",
            "codex",
            "--stamp",
            "cfg-run",
            "--prompt",
            "hello",
            "--no-sync",
        ]
    )
    assert rc == EXIT_OK
    payload = json.loads(capsys.readouterr().out)
    expected_wt = (custom_wt_base / f"{repo.name}-cfg-run").resolve()
    expected_log = (custom_wt_base / ".logs" / f"{repo.name}-cfg-run.log").resolve()
    assert Path(payload["wt_dir"]) == expected_wt
    assert Path(payload["log_path"]) == expected_log
    assert expected_wt.is_dir()
    assert expected_log.is_file()
    assert not (repo.parent / ".wt").exists()
