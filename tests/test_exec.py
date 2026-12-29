from __future__ import annotations

import json
import os
import signal
import sqlite3
import subprocess
import sys
import time
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from legion.cli.main import main
from legion.config import ApprovalsConfig, LegionConfig, load_config
from legion.domain.errors import EXIT_EXEC_FAILED, EXIT_INVALID_INPUT, EXIT_OK, ExecPolicyError
from legion.domain.models import (
    DispatchState,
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


class _StaticPoller:
    def __init__(self, snap: ProviderQuotaSnapshot) -> None:
        self._snap = snap

    def poll(self, poll_started_at_utc: datetime) -> ProviderQuotaSnapshot:
        return ProviderQuotaSnapshot(
            provider=self._snap.provider,
            status=QuotaStatus.FRESH,
            poll_started_at_utc=poll_started_at_utc,
            polled_at_utc=poll_started_at_utc,
            used_5h_bps=self._snap.used_5h_bps,
            reset_5h_at_utc=self._snap.reset_5h_at_utc,
            used_wk_bps=self._snap.used_wk_bps,
            reset_wk_at_utc=self._snap.reset_wk_at_utc,
            plan_type="test",
        )


def _fresh_snap(provider: QuotaProvider, now: datetime, *, used_wk_bps: int = 1000) -> ProviderQuotaSnapshot:
    return ProviderQuotaSnapshot(
        provider=provider,
        status=QuotaStatus.FRESH,
        poll_started_at_utc=now,
        polled_at_utc=now,
        used_5h_bps=500,
        reset_5h_at_utc=now + timedelta(hours=4),
        used_wk_bps=used_wk_bps,
        reset_wk_at_utc=now + timedelta(days=5),
    )


def _py_basename() -> str:
    return Path(sys.executable).name


def _make_service(tmp_path: Path, *, allow_python: bool = True, kill_grace_sec: float = 0.2) -> LegionService:
    now = datetime.now(UTC)
    allowed: dict[Provider, tuple[str, ...]] = {
        Provider.PRIME: (_py_basename(),) if allow_python else ("prime-agent",),
        Provider.OPENAI: (_py_basename(),) if allow_python else ("codex",),
        Provider.GOOGLE: (_py_basename(),) if allow_python else ("agy",),
        Provider.LOCAL: (_py_basename(),) if allow_python else (),
    }
    cfg = LegionConfig(
        approvals=ApprovalsConfig(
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
        ),
        adapters={k: replace(a, executable=sys.executable) for k, a in LegionConfig().adapters.items()},
        exec_allowed_binaries=allowed,
        exec_kill_grace_sec=kill_grace_sec,
    )
    return LegionService(
        config=cfg,
        state_dir=tmp_path,
        agy_poller=_StaticPoller(_fresh_snap(QuotaProvider.GOOGLE, now, used_wk_bps=1000)),
        codex_poller=_StaticPoller(_fresh_snap(QuotaProvider.OPENAI, now, used_wk_bps=4000)),
    )


def _read_attempts(state_dir: Path) -> list[dict[str, Any]]:
    path = state_dir / "telemetry" / "attempts.jsonl"
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _write_test_config(path: Path) -> None:
    py_name = _py_basename()
    path.write_text(
        f"""
[approvals]
providers=["google","openai","prime-intellect","local"]
models=["gemini-4-helium","gemini-4-carbon","gpt-6.2-sol","gpt-6.3-astra","intellect-4","qwen4-35b-a3b"]
[adapters.codex]
executable = "{sys.executable}"
[adapters.agy]
executable = "{sys.executable}"
[adapters.prime]
executable = "{sys.executable}"
[exec]
heartbeat_fraction = 0.3
kill_grace_sec = 0.2

[exec.allowed_binaries]
prime = ["{py_name}"]
openai = ["{py_name}"]
google = ["{py_name}"]
local = ["{py_name}"]
""".strip()
        + "\n",
        encoding="utf-8",
    )


def test_exec_prime_happy_path_defer_and_record_via_dispatch_id(
    tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    cfg_path = tmp_path / "legion.toml"
    _write_test_config(cfg_path)
    state_dir = tmp_path / "state"

    rc_route = main(
        [
            "--config",
            str(cfg_path),
            "--state-dir",
            str(state_dir),
            "route",
            "--campaign-id",
            "camp-prime",
            "--task-id",
            "t1",
            "--attempt-id",
            "a1",
            "--kind",
            "IMPLEMENTATION",
            "--sensitivity",
            "nonsensitive",
            "--json",
        ]
    )
    assert rc_route == EXIT_OK
    route_out = json.loads(capfd.readouterr().out)
    assert route_out["selected"]["provider"] == "prime"
    assert route_out["lease_id"] is None
    dispatch_id = route_out["dispatch_id"]
    assert dispatch_id is not None

    rc_exec = main(
        [
            "--config",
            str(cfg_path),
            "--state-dir",
            str(state_dir),
            "exec",
            "--dispatch-id",
            dispatch_id,
            "--json",
            "--",
            sys.executable,
            "-c",
            "print('worker stdout noise')",
        ]
    )
    assert rc_exec == EXIT_OK
    captured = capfd.readouterr()
    # --json keeps stdout pure JSON while routing child stdout to stderr.
    exec_out = json.loads(captured.out)
    assert "worker stdout noise" in captured.err
    assert exec_out["succeeded"] is True
    assert exec_out["child_exit_code"] == 0
    assert exec_out["dispatch"]["state"] == "completed"
    assert exec_out["recorded_outcome"] is None
    assert _read_attempts(state_dir) == []

    # Deferred attempt recording via --dispatch-id auto-populates metadata and duration.
    rc_rec = main(
        [
            "--config",
            str(cfg_path),
            "--state-dir",
            str(state_dir),
            "record",
            "--event",
            "attempt",
            "--dispatch-id",
            dispatch_id,
            "--outcome",
            "ACCEPTED",
            "--json",
        ]
    )
    assert rc_rec == EXIT_OK
    _ = json.loads(capfd.readouterr().out)
    attempts = _read_attempts(state_dir)
    assert len(attempts) == 1
    assert attempts[0]["campaign_id"] == "camp-prime"
    assert attempts[0]["task_id"] == "t1"
    assert attempts[0]["attempt_id"] == "a1"
    assert attempts[0]["provider"] == "prime"
    assert attempts[0]["model"] == "intellect-4"
    assert attempts[0]["outcome"] == "ACCEPTED"
    assert attempts[0]["measurement_status"] == "measured"
    assert attempts[0]["duration_sec"] is not None


def test_exec_metered_cloud_on_zero_accept_and_lease_id_alias(tmp_path: Path) -> None:
    svc = _make_service(tmp_path)
    dec = svc.route(
        RouteRequest(
            campaign_id="camp-cloud",
            task_id="t1",
            attempt_id="a1",
            kind=TaskKind.IMPLEMENTATION,
            sensitivity=Sensitivity.IN_HOUSE,
        )
    )
    assert dec.lease_id is not None
    assert dec.dispatch_id is not None

    res = svc.exec_dispatch(
        cmd=[sys.executable, "-c", "import sys; sys.exit(0)"],
        lease_id=dec.lease_id,
        on_zero="accept",
    )
    assert res.succeeded is True
    assert res.dispatch.state is DispatchState.COMPLETED
    assert res.lease_state is LeaseState.PENDING_POLL_RELEASE
    assert res.recorded_outcome is Outcome.ACCEPTED
    attempts = _read_attempts(tmp_path)
    assert len(attempts) == 1
    assert attempts[0]["lease_id"] == dec.lease_id
    assert attempts[0]["outcome"] == "ACCEPTED"


def test_exec_binary_allowlist_and_single_use_enforcement(tmp_path: Path) -> None:
    svc_strict = _make_service(tmp_path, allow_python=False)
    dec = svc_strict.route(
        RouteRequest(
            campaign_id="camp-pol",
            task_id="t1",
            attempt_id="a1",
            kind=TaskKind.IMPLEMENTATION,
            sensitivity=Sensitivity.NONSENSITIVE,
        )
    )
    assert dec.dispatch_id is not None

    with pytest.raises(ExecPolicyError) as exc_info:
        svc_strict.exec_dispatch(
            cmd=[sys.executable, "-c", "pass"],
            dispatch_id=dec.dispatch_id,
        )
    assert exc_info.value.exit_code == EXIT_INVALID_INPUT
    assert exc_info.value.error_code == "EXEC_POLICY_VIOLATION"
    # Failed policy check must NOT consume the dispatch.
    assert svc_strict.get_dispatch(dispatch_id=dec.dispatch_id).state is DispatchState.PENDING

    # Now execute with an allowed binary via a configured service on the same state_dir.
    svc_allowed = _make_service(tmp_path, allow_python=True)
    res = svc_allowed.exec_dispatch(
        cmd=[sys.executable, "-c", "pass"],
        dispatch_id=dec.dispatch_id,
    )
    assert res.succeeded is True
    assert res.dispatch.state is DispatchState.COMPLETED

    # Second execution on the same dispatch is rejected.
    with pytest.raises(ExecPolicyError):
        svc_allowed.exec_dispatch(
            cmd=[sys.executable, "-c", "pass"],
            dispatch_id=dec.dispatch_id,
        )


def test_exec_nonzero_exit_records_error_and_marks_lease_pending(tmp_path: Path) -> None:
    svc = _make_service(tmp_path)
    dec = svc.route(
        RouteRequest(
            campaign_id="camp-err",
            task_id="t1",
            attempt_id="a1",
            kind=TaskKind.IMPLEMENTATION,
            sensitivity=Sensitivity.IN_HOUSE,
        )
    )
    assert dec.dispatch_id is not None
    assert dec.lease_id is not None

    res = svc.exec_dispatch(
        cmd=[sys.executable, "-c", "import sys; sys.exit(42)"],
        dispatch_id=dec.dispatch_id,
    )
    assert res.succeeded is False
    assert res.child_exit_code == 42
    assert res.dispatch.state is DispatchState.FAILED
    assert res.lease_state is LeaseState.PENDING_POLL_RELEASE
    assert res.recorded_outcome is Outcome.ERROR

    attempts = _read_attempts(tmp_path)
    assert len(attempts) == 1
    assert attempts[0]["outcome"] == "ERROR"
    assert "42" in (attempts[0]["notes"] or "")


def test_exec_timeout_reaps_process_group_and_records_stall_retry(tmp_path: Path) -> None:
    svc = _make_service(tmp_path, kill_grace_sec=0.15)
    dec = svc.route(
        RouteRequest(
            campaign_id="camp-to",
            task_id="t1",
            attempt_id="a1",
            kind=TaskKind.IMPLEMENTATION,
            sensitivity=Sensitivity.IN_HOUSE,
        )
    )
    assert dec.dispatch_id is not None

    pid_file = tmp_path / "grandchild.pid"
    script = (
        "import subprocess, sys, time\n"
        "from pathlib import Path\n"
        f"p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
        f"Path({str(pid_file)!r}).write_text(str(p.pid), encoding='utf-8')\n"
        "time.sleep(60)\n"
    )
    res = svc.exec_dispatch(
        cmd=[sys.executable, "-c", script],
        dispatch_id=dec.dispatch_id,
        timeout_sec=0.4,
    )
    assert res.succeeded is False
    assert res.timed_out is True
    assert res.dispatch.state is DispatchState.TIMED_OUT
    assert res.lease_state is LeaseState.PENDING_POLL_RELEASE
    assert res.recorded_outcome is Outcome.STALL_RETRY

    assert pid_file.is_file()
    gpid = int(pid_file.read_text(encoding="utf-8").strip())
    # Give the OS a brief moment to finish terminating the grandchild (zombies in
    # container/sandbox PID namespaces still answer os.kill(pid, 0), so check /proc).
    deadline = time.monotonic() + 2.0
    terminated = False
    while time.monotonic() < deadline:
        try:
            os.kill(gpid, 0)
        except ProcessLookupError:
            terminated = True
            break
        status_path = Path(f"/proc/{gpid}/status")
        if status_path.is_file() and "State:\tZ" in status_path.read_text(encoding="utf-8"):
            terminated = True
            break
        time.sleep(0.05)
    assert terminated is True


def test_exec_sigterm_cancels_lease_and_reaps_child(tmp_path: Path) -> None:
    cfg_path = tmp_path / "legion.toml"
    _write_test_config(cfg_path)
    state_dir = tmp_path / "state"

    # Seed a metered cloud route directly via LegionService so we don't need live agy/codex.
    svc = _make_service(state_dir)
    dec = svc.route(
        RouteRequest(
            campaign_id="camp-sig",
            task_id="t1",
            attempt_id="a1",
            kind=TaskKind.IMPLEMENTATION,
            sensitivity=Sensitivity.IN_HOUSE,
        )
    )
    assert dec.dispatch_id is not None
    assert dec.lease_id is not None

    pid_file = state_dir / "child.pid"
    child_script = (
        "import os, time\n"
        "from pathlib import Path\n"
        f"Path({str(pid_file)!r}).write_text(str(os.getpid()), encoding='utf-8')\n"
        "time.sleep(60)\n"
    )
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "legion.cli.main",
            "--config",
            str(cfg_path),
            "--state-dir",
            str(state_dir),
            "exec",
            "--dispatch-id",
            dec.dispatch_id,
            "--json",
            "--",
            sys.executable,
            "-c",
            child_script,
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )

    wait_deadline = time.monotonic() + 5.0
    while not pid_file.is_file() and time.monotonic() < wait_deadline:
        time.sleep(0.05)
    assert pid_file.is_file(), "child did not start in time"
    child_pid = int(pid_file.read_text(encoding="utf-8").strip())

    proc.send_signal(signal.SIGTERM)
    out_bytes, _ = proc.communicate(timeout=5.0)
    assert proc.returncode == EXIT_EXEC_FAILED

    payload = json.loads(out_bytes.decode("utf-8"))
    assert payload["succeeded"] is False
    assert payload["interrupted_signal"] == int(signal.SIGTERM)
    assert payload["dispatch"]["state"] == "cancelled"
    assert payload["lease_state"] == "cancelled"
    assert payload["recorded_outcome"] == "CANCELLED"

    # Child process must be dead.
    with pytest.raises(ProcessLookupError):
        os.kill(child_pid, 0)

    attempts = _read_attempts(state_dir)
    assert len(attempts) == 1
    assert attempts[0]["outcome"] == "CANCELLED"


def test_exec_lease_heartbeat_renews_lease_while_running(tmp_path: Path) -> None:
    svc = _make_service(tmp_path)
    dec = svc.route(
        RouteRequest(
            campaign_id="camp-hb",
            task_id="t1",
            attempt_id="a1",
            kind=TaskKind.IMPLEMENTATION,
            sensitivity=Sensitivity.IN_HOUSE,
            lease_ttl_sec=120,
        )
    )
    assert dec.dispatch_id is not None
    assert dec.lease_id is not None

    db_path = tmp_path / "state" / "coord.sqlite3"
    with sqlite3.connect(db_path) as conn:
        before_exp = conn.execute(
            "SELECT expires_at_utc FROM leases WHERE lease_id = ?",
            (dec.lease_id,),
        ).fetchone()[0]

    res = svc.exec_dispatch(
        cmd=[sys.executable, "-c", "import time; time.sleep(0.25)"],
        dispatch_id=dec.dispatch_id,
        heartbeat_interval_override_sec=0.05,
    )
    assert res.succeeded is True

    with sqlite3.connect(db_path) as conn:
        after_exp = conn.execute(
            "SELECT expires_at_utc FROM leases WHERE lease_id = ?",
            (dec.lease_id,),
        ).fetchone()[0]

    assert after_exp > before_exp


def test_exec_passthrough_flag_isolation_and_log_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg_path = tmp_path / "legion.toml"
    _write_test_config(cfg_path)
    loaded = load_config(cfg_path)
    assert loaded.exec_heartbeat_fraction == pytest.approx(0.3)
    assert loaded.allowed_binaries_for(Provider.PRIME) == (_py_basename(),)

    state_dir = tmp_path / "state"
    rc_route = main(
        [
            "--config",
            str(cfg_path),
            "--state-dir",
            str(state_dir),
            "route",
            "--campaign-id",
            "camp-flags",
            "--task-id",
            "t1",
            "--attempt-id",
            "a1",
            "--kind",
            "IMPLEMENTATION",
            "--sensitivity",
            "nonsensitive",
            "--json",
        ]
    )
    assert rc_route == EXIT_OK
    dispatch_id = json.loads(capsys.readouterr().out)["dispatch_id"]

    log_file = tmp_path / "worker.log"
    rc_exec = main(
        [
            "--config",
            str(cfg_path),
            "--state-dir",
            str(state_dir),
            "exec",
            "--dispatch-id",
            dispatch_id,
            "--log-file",
            str(log_file),
            "--",
            sys.executable,
            "-c",
            "import sys; print('ARGS:', ' '.join(sys.argv[1:]))",
            "--json",
            "--help",
        ]
    )
    assert rc_exec == EXIT_OK
    text_out = capsys.readouterr().out
    # Because --json was AFTER --, legion must emit text output (not JSON).
    assert text_out.startswith(f"Exec {dispatch_id}:")
    assert "ARGS: --json --help" in log_file.read_text(encoding="utf-8")


def test_revocation_and_executable_rejection_leave_dispatch_pending(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    svc = _make_service(tmp_path)
    decision = svc.route(RouteRequest("c", "t", "a", TaskKind.IMPLEMENTATION, Sensitivity.NONSENSITIVE))
    dispatch = decision.dispatch_id
    assert dispatch
    monkeypatch.setattr("legion.service.run_subprocess", lambda *a, **kw: pytest.fail("unexpected spawn"))
    revoked = LegionService(
        config=replace(svc._config, approvals=ApprovalsConfig(explicit=True)), state_dir=tmp_path
    )
    with pytest.raises(ExecPolicyError, match="PROVIDER_UNAPPROVED"):
        revoked.exec_dispatch(dispatch_id=dispatch, cmd=[sys.executable])
    other = tmp_path / _py_basename()
    other.write_text("#!/bin/sh\nexit 1\n")
    other.chmod(0o700)
    with pytest.raises(ExecPolicyError, match="executable"):
        svc.exec_dispatch(dispatch_id=dispatch, cmd=[str(other)])
    assert svc.get_dispatch(dispatch_id=dispatch).state is DispatchState.PENDING


def test_live_profile_and_persisted_provenance(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from legion.domain.models import AssuranceTier

    svc = _make_service(tmp_path)
    profile = replace(svc._config.get_profile(), name="audit")
    svc._config.profiles["audit"] = profile
    decision = svc.route(
        RouteRequest(
            "c",
            "t",
            "a",
            TaskKind.CODE_REVIEW,
            Sensitivity.IN_HOUSE,
            AssuranceTier.HIGH_ASSURANCE,
            author_provider=Provider.GOOGLE,
            author_model="gemini-4-carbon",
            profile="audit",
        )
    )
    assert decision.dispatch_id
    record = svc.get_dispatch(dispatch_id=decision.dispatch_id)
    assert (record.profile, record.profile_fingerprint, record.sensitivity, record.assurance_tier) == (
        "audit",
        profile.fingerprint(),
        "in_house",
        AssuranceTier.HIGH_ASSURANCE.value,
    )
    assert (record.author_provider, record.author_model) == ("google", "gemini-4-carbon")
    narrowed = replace(profile, restrictions=replace(profile.restrictions, allowed_models=()))
    config = replace(svc._config, profiles={**svc._config.profiles, "audit": narrowed})
    live = LegionService(config=config, state_dir=tmp_path)
    monkeypatch.setattr("legion.service.run_worker", lambda **kw: pytest.fail("unexpected spawn"))
    with pytest.raises(ExecPolicyError, match="PROFILE_MODEL_RESTRICTED"):
        live.run_worker_dispatch(
            dispatch_id=decision.dispatch_id,
            provider="codex",
            mode="review",
            repo_root=tmp_path,
            task="review",
        )
    assert live.get_dispatch(dispatch_id=decision.dispatch_id).state is DispatchState.PENDING


def test_telemetry_failure_after_finish(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    svc = _make_service(tmp_path)
    decision = svc.route(RouteRequest("c", "t", "a", TaskKind.IMPLEMENTATION, Sensitivity.NONSENSITIVE))

    def fail(_: bytes) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(svc._logger, "append_attempt_bytes", fail)
    with pytest.raises(OSError, match="disk full"):
        svc.exec_dispatch(
            dispatch_id=decision.dispatch_id, cmd=[sys.executable, "-c", "pass"], on_zero="accept"
        )
    assert svc.get_dispatch(dispatch_id=decision.dispatch_id).state is DispatchState.COMPLETED
