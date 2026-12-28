"""Run the offline HTTP fixture through the real route, process and worktree APIs."""

import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

import pytest

from legion.config import LegionConfig
from legion.domain.errors import InvalidInputError, WorktreePolicyError
from legion.domain.models import (
    DispatchState,
    Privacy,
    RouteRequest,
    Sensitivity,
    SystemClock,
    TaskKind,
)
from legion.service import LegionService
from legion.worker import pi_policy
from legion.worktree import extract_patch


def main() -> None:
    for privacy, gate in (
        (Privacy.PUBLIC, "python3 -c 'from a import x; assert x == 2'"),
        (Privacy.PRIVATE, "python3 -c 'from a import x; assert x == 2'"),
        (Privacy.PUBLIC, "false"),
    ):
        fixture_run(privacy, gate)
    fixture_run(Privacy.PRIVATE, "true", direct=pi_policy.DIRECT_MODELS[0])
    for model in pi_policy.DIRECT_MODELS[1:]:
        fixture_run(Privacy.PRIVATE, "true", direct=model)
    test_cancellation("startup", signal.SIGTERM)
    test_cancellation("startup", signal.SIGINT)
    test_cancellation("request", signal.SIGTERM)
    test_cancellation("request", signal.SIGINT)
    test_cancellation("gate", signal.SIGTERM)
    fixture_run(Privacy.PUBLIC, "true", cancel="publish")
    fixture_run(Privacy.PUBLIC, "true", cancel="rename")


def fixture_run(
    privacy: Privacy, gate: str, *, cancel: str = "", direct: pi_policy.PiModel | None = None
) -> None:
    with tempfile.TemporaryDirectory(dir=os.environ.get("PI_FIXTURE_PARENT")) as tmp:
        root = Path(tmp)
        repo = root / "repo"
        repo.mkdir()
        (repo / "a.py").write_text("x = 1\n")
        (repo / "AGENTS.md").write_text("Avoid changing tests.\n")
        (repo / "locked.py").write_text("assert True\n")
        for args in (
            ["init", "-q"],
            ["add", "."],
            ["-c", "user.name=Test", "-c", "user.email=test@example.com", "commit", "-qm", "base"],
        ):
            subprocess.run(["git", *args], cwd=repo, check=True)
        model = direct or (pi_policy.MODELS[-1] if privacy is Privacy.PRIVATE else pi_policy.MODELS[2])
        policy = {
            "model": model.id,
            "endpoint": model.tag,
            "verified_at": datetime.now(UTC).date().isoformat(),
            "source": "https://example.com/fixture",
            "no_training": True,
            "no_improvement": True,
            "zdr_only": True,
            "no_logging": True,
            "no_byok": True,
            "accept_legal_exceptions": True,
        }
        policy["free_only"] = True
        which = pi_policy.shutil.which
        if model.provider.value == "opencode":
            pi_policy.shutil.which = lambda name: "/usr/bin/fixture" if name == "opencode" else which(name)
        service = LegionService(
            config=LegionConfig(pi_private=policy, pi_groq=policy, pi_opencode=policy),
            state_dir=root / "state",
            clock=SystemClock(),
        )
        decision = service.route(
            RouteRequest(
                "fixture",
                cancel or "fix",
                "1",
                TaskKind.IMPLEMENTATION,
                Sensitivity.NONSENSITIVE,
                pi_model=model.id,
                privacy=privacy,
            )
        )
        assert decision.selected
        assert decision.selected.provider is model.provider
        assert decision.dispatch_id
        os.environ[f"LEGION_{model.provider.value.upper()}_API_KEY"] = "test-only"
        fixture = Path(__file__).with_name("dispatch.mjs").resolve()
        original_rename = Path.rename
        try:
            if cancel == "rename":

                def interrupt_rename(path, target):
                    result = original_rename(path, target)
                    if path.name == "pending-report.txt":
                        signal.raise_signal(signal.SIGTERM)
                    return result

                Path.rename = interrupt_rename
            if cancel == "publish":
                # Deliver a signal after the supervisor returns, at the publication decision.
                original = Path.is_file

                def interrupt(path):
                    if path.name == "pending-report.txt":
                        signal.raise_signal(signal.SIGTERM)
                    return original(path)

                Path.is_file = interrupt
            pi_policy.RUNNER = fixture
            endpoint = {
                "model_id": model.id,
                "tag": model.tag,
                "status": 0,
                "context_length": model.context,
                "max_completion_tokens": model.max_output,
                "pricing": {"prompt": "0", "completion": "0"},
                "supported_parameters": [
                    "tools",
                    "max_tokens",
                    "reasoning",
                    "temperature",
                    "top_p",
                    "reasoning_effort",
                ],
                "safety_retention": False,
                "supports_implicit_caching": False,
            }

            def discovery(_model):
                if cancel == "startup":
                    (root / "startup").write_text(decision.dispatch_id)
                    time.sleep(10)
                return endpoint

            pi_policy.fetch_endpoint = discovery
            pi_policy.public_data = lambda path: [endpoint] if path == "/endpoints/zdr" else []
            result = service.run_worker_dispatch(
                provider="pi",
                repo_root=repo,
                mode="implement",
                task="Set x to two.",
                dispatch_id=decision.dispatch_id,
                owned_paths=["a.py"],
                locked_test_paths=["locked.py"],
                gate_cmd=gate,
                on_zero="accept",
            )
            print(json.dumps(result.diagnostics))
            if cancel:
                assert result.interrupted_signal in (signal.SIGTERM, signal.SIGINT)
                assert result.exit_code != 0
                assert result.diagnostics["error"] == "cancelled"
                assert result.recorded_outcome == "CANCELLED"
                assert not result.check_result.ok
                record = service.get_dispatch(dispatch_id=decision.dispatch_id)
                assert record.state == DispatchState.CANCELLED
                assert record.finished_at_utc is not None
                with pytest.raises(InvalidInputError, match="terminal dispatch replay"):
                    service.route(
                        RouteRequest(
                            "fixture",
                            cancel,
                            "1",
                            TaskKind.IMPLEMENTATION,
                            Sensitivity.NONSENSITIVE,
                            pi_model=model.id,
                            privacy=privacy,
                        )
                    )
                assert not Path(result.report_path).exists()
                with pytest.raises(WorktreePolicyError):
                    extract_patch(Path(result.job_dir))
                requests = Path(result.worktree_path, "requests")
                if cancel != "request":
                    assert not requests.exists()
                else:
                    assert requests.read_text() == "one\n"
                return
            if gate == "false":
                assert result.exit_code != 0
                assert result.diagnostics["error"] == "verification_failed"
                assert not result.check_result.ok
                assert not Path(result.report_path).exists()
                assert service.get_dispatch(dispatch_id=decision.dispatch_id).state == DispatchState.FAILED
                with pytest.raises(WorktreePolicyError):
                    extract_patch(Path(result.job_dir))
                return
            assert result.exit_code == 0
            assert result.check_result
            assert result.check_result.ok
            assert result.usage
            assert result.usage.input_tokens == 300
            if model.provider.value == "opencode":
                assert result.usage.output_tokens == 30
            else:
                assert result.usage.total_tokens == 330
            assert result.usage.cost_usd == 0
            assert Path(result.report_path).read_text() == "Fixed.\n"
            assert (repo / "a.py").read_text() == "x = 1\n"
            assert "Set x" not in Path(result.stdout_log).read_text()
            assert "test-only" not in Path(result.stdout_log).read_text()
            assert service.get_dispatch(dispatch_id=decision.dispatch_id).input_tokens == 300
            patch = extract_patch(Path(result.job_dir))
            assert patch.touched_paths == ("a.py",)
        finally:
            if cancel == "rename":
                Path.rename = original_rename
            if cancel == "publish":
                Path.is_file = original
            pi_policy.shutil.which = which
            os.environ.pop(f"LEGION_{model.provider.value.upper()}_API_KEY")


def test_cancellation(phase: str, sig: signal.Signals) -> None:
    with (
        tempfile.TemporaryDirectory() as tmp,
        subprocess.Popen(
            [sys.executable, str(Path(__file__).resolve()), "--cancel", phase],
            env={**os.environ, "PI_FIXTURE_PARENT": tmp},
        ) as proc,
    ):
        deadline = time.monotonic() + 8
        ready = []
        while not ready and time.monotonic() < deadline and proc.poll() is None:
            time.sleep(0.01)
            pattern = "*/startup" if phase == "startup" else "*/state/worktree_jobs/*/wt/ready"
            ready = list(Path(tmp).glob(pattern))
        if not ready:
            proc.kill()
            raise RuntimeError("Synthetic worker did not reach the HTTP boundary")
        if phase == "startup":
            proc.send_signal(sig)
            assert proc.wait(timeout=5) == 0
        else:
            child = int(ready[0].read_text())
            proc.send_signal(sig)
            assert proc.wait(timeout=5) == 0
            with pytest.raises(ProcessLookupError):
                os.killpg(child, 0)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--cancel"]:
        fixture_run(Privacy.PUBLIC, "true", cancel=sys.argv[2])
    else:
        main()
