"""Regression controls for Pi dispatch and worker lifecycle."""

import contextlib
import json
import os
import signal
import sqlite3
import subprocess
import sys
import time

import pytest

from legion.config import LegionConfig
from legion.domain.errors import ExecPolicyError, InvalidInputError, NoEligibleProviderError
from legion.domain.models import (
    DispatchState,
    Privacy,
    Provider,
    RouteRequest,
    Sensitivity,
    SystemClock,
    TaskKind,
)
from legion.service import LegionService
from legion.worker import pi_policy


def request(kind, *, model=pi_policy.MODELS[2].id, attempt="1", author=None):
    return RouteRequest(
        "campaign",
        "task",
        attempt,
        kind,
        Sensitivity.NONSENSITIVE,
        author_provider=author,
        pi_model=model,
        privacy=Privacy.PUBLIC if model else None,
    )


def service(state):
    return LegionService(config=LegionConfig(), state_dir=state, clock=SystemClock())


def test_pi_dispatch_kind_and_independent_review(tmp_path, pi_catalog):
    svc = service(tmp_path)
    with pytest.raises(NoEligibleProviderError, match="unsupported Pi task kind"):
        svc.route(request(TaskKind.TEST_DESIGN))
    for author in (None, Provider.OPENROUTER):
        with pytest.raises(NoEligibleProviderError, match="independent"):
            svc.route(request(TaskKind.CODE_REVIEW, author=author))
    decision = svc.route(request(TaskKind.IMPLEMENTATION))
    assert decision.dispatch_id
    with pytest.raises(InvalidInputError, match="mode"):
        svc.run_worker_dispatch(
            dispatch_id=decision.dispatch_id, repo_root=tmp_path, provider="pi", mode="review", task="Review"
        )
    assert svc.get_dispatch(dispatch_id=decision.dispatch_id).state is DispatchState.PENDING
    # An earlier release could issue this receipt. Neither mode should honor it.
    with sqlite3.connect(tmp_path / "state/coord.sqlite3") as db:
        db.execute(
            "UPDATE dispatches SET kind = 'TEST_DESIGN' WHERE dispatch_id = ?", (decision.dispatch_id,)
        )
    for mode in ("implement", "review"):
        with pytest.raises(InvalidInputError, match="kind"):
            svc.run_worker_dispatch(
                dispatch_id=decision.dispatch_id,
                repo_root=tmp_path,
                provider="pi",
                mode=mode,
                task="Review",
                owned_paths=["a.py"],
                gate_cmd="true",
            )


@pytest.mark.parametrize("author", [None, Provider.OPENROUTER])
def test_review_receipt_requires_independent_author(tmp_path, author, pi_catalog):
    svc = service(tmp_path)
    from dataclasses import replace

    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "a.py").write_text("x = 1\n")
    for cmd in (
        ["init", "-q"],
        ["add", "."],
        ["-c", "user.name=Test", "-c", "user.email=test@example.org", "commit", "-qm", "base"],
    ):
        subprocess.run(["git", *cmd], cwd=repo, check=True)
    decision = svc.route(
        replace(
            request(TaskKind.CODE_REVIEW, author=Provider.PRIME, model=pi_policy.MODELS[-1].id),
            repo=str(repo),
            pi_reads=("a.py",),
            pi_task_digest=pi_policy.pi_review.digest(b"Review"),
        )
    )
    assert svc.get_dispatch(dispatch_id=decision.dispatch_id).author_provider == Provider.PRIME
    with sqlite3.connect(tmp_path / "state/coord.sqlite3") as db:
        db.execute(
            "UPDATE dispatches SET author_provider=? WHERE dispatch_id=?", (author, decision.dispatch_id)
        )
    with pytest.raises(ExecPolicyError, match="independent"):
        svc.run_worker_dispatch(
            dispatch_id=decision.dispatch_id,
            repo_root=repo,
            provider="pi",
            mode="review",
            task="Review",
            read_paths=["a.py"],
        )
    assert svc.get_dispatch(dispatch_id=decision.dispatch_id).state == DispatchState.PENDING


def test_legacy_local_null_never_upgrades_to_public(tmp_path):
    svc = service(tmp_path)
    first = svc.route(RouteRequest("campaign", "task", "1", TaskKind.IMPLEMENTATION, Sensitivity.LOCAL_ONLY))
    with sqlite3.connect(tmp_path / "state/coord.sqlite3") as db:
        db.execute("UPDATE dispatches SET privacy=NULL WHERE dispatch_id=?", (first.dispatch_id,))
    second = svc.route(request(TaskKind.IMPLEMENTATION, model=None, attempt="2"))
    assert second.selected.provider == Provider.LOCAL
    with pytest.raises(NoEligibleProviderError, match="privacy_ineligible"):
        svc.route(request(TaskKind.IMPLEMENTATION, attempt="3"))
    with pytest.raises(InvalidInputError, match="Unverified parent"):
        svc.route(
            RouteRequest(
                "campaign",
                "child",
                "1",
                TaskKind.IMPLEMENTATION,
                Sensitivity.NONSENSITIVE,
                parent_dispatch_id=first.dispatch_id,
                privacy=Privacy.PUBLIC,
            )
        )


@pytest.mark.parametrize("provider", [Provider.PRIME, Provider.OPENAI, Provider.GOOGLE])
def test_legacy_null_privacy_preserves_prime_only_for_legacy(tmp_path, provider):
    svc = service(tmp_path)
    first = svc.route(request(TaskKind.IMPLEMENTATION, model=None))
    assert first.dispatch_id
    with sqlite3.connect(tmp_path / "state/coord.sqlite3") as db:
        db.execute(
            "UPDATE dispatches SET privacy = NULL, state = 'failed', provider=? WHERE dispatch_id = ?",
            (provider, first.dispatch_id),
        )
    second = svc.route(request(TaskKind.IMPLEMENTATION, model=None, attempt="2"))
    assert second.selected.provider is Provider.PRIME
    with pytest.raises(NoEligibleProviderError, match="privacy_ineligible"):
        svc.route(request(TaskKind.IMPLEMENTATION, attempt="3"))


@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGINT])
def test_worker_signal_reaps_group(tmp_path, sig):
    ready = tmp_path / "ready"
    child = tmp_path / "worker.py"
    child.write_text(
        "import os, pathlib, signal, time\n"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        "signal.signal(signal.SIGINT, signal.SIG_IGN)\n"
        "pathlib.Path('ready').write_text(str(os.getpid()))\n"
        "time.sleep(10)\n"
        "pathlib.Path('report.txt').write_text('late')\n"
    )
    code = """
import json, sys
from pathlib import Path
from legion.worker.adapters import WorkerCommandSpec
from legion.worker.runner import _execute
spec = WorkerCommandSpec("pi", "review", (sys.executable, "worker.py"), {}, "fixture", Path("report.txt"))
result = _execute(spec, sys.executable, Path.cwd(), Path("stdout"), Path("stderr"), 20)
print(json.dumps({"signal": result.interrupted_signal, "exit": result.exit_code}))
"""
    with subprocess.Popen([sys.executable, "-c", code], cwd=tmp_path, stdout=subprocess.PIPE) as parent:
        pgid = None
        try:
            deadline = time.monotonic() + 5
            while not ready.exists() and time.monotonic() < deadline:
                time.sleep(0.01)
            pgid = int(ready.read_text())
            parent.send_signal(sig)
            output, _ = parent.communicate(timeout=5)
            assert parent.returncode == 0
            result = json.loads(output)
            assert result["signal"] == sig
            assert result["exit"] != 0
            with pytest.raises(ProcessLookupError):
                os.killpg(pgid, 0)
            assert not (tmp_path / "report.txt").exists()
        finally:
            if parent.poll() is None:
                parent.kill()
            if pgid:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(pgid, signal.SIGKILL)
