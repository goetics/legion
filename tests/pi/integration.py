"""Run the offline HTTP fixture through the real route, process and worktree APIs."""

import json
import os
import subprocess
import tempfile
from pathlib import Path

from legion.config import LegionConfig
from legion.domain.models import Privacy, Provider, RouteRequest, Sensitivity, SystemClock, TaskKind
from legion.service import LegionService
from legion.worker import pi_policy
from legion.worktree import extract_patch


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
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
        model = pi_policy.MODELS[2]
        service = LegionService(config=LegionConfig(), state_dir=root / "state", clock=SystemClock())
        decision = service.route(
            RouteRequest(
                "fixture",
                "fix",
                "1",
                TaskKind.IMPLEMENTATION,
                Sensitivity.NONSENSITIVE,
                pi_model=model.id,
                privacy=Privacy.PUBLIC,
            )
        )
        assert decision.selected
        assert decision.selected.provider is Provider.OPENROUTER
        assert decision.dispatch_id
        os.environ["LEGION_OPENROUTER_API_KEY"] = "test-only"
        fixture = Path(__file__).with_name("dispatch.mjs").resolve()
        try:
            pi_policy.RUNNER = fixture
            pi_policy.fetch_endpoint = lambda _: {
                "model_id": model.id,
                "tag": model.tag,
                "status": 0,
                "context_length": model.context,
                "max_completion_tokens": model.max_output,
                "pricing": {"prompt": "0", "completion": "0"},
                "supported_parameters": ["tools", "max_tokens", "reasoning", "temperature", "top_p"],
            }
            result = service.run_worker_dispatch(
                provider="pi",
                repo_root=repo,
                mode="implement",
                task="Set x to two.",
                dispatch_id=decision.dispatch_id,
                owned_paths=["a.py"],
                locked_test_paths=["locked.py"],
                gate_cmd="python3 -c 'from a import x; assert x == 2'",
                on_zero="accept",
            )
            print(json.dumps(result.diagnostics))
            assert result.exit_code == 0
            assert result.check_result
            assert result.check_result.ok
            assert result.usage
            assert result.usage.input_tokens == 300
            assert result.usage.total_tokens == 330
            assert result.usage.cost_usd == 0
            assert Path(result.report_path).read_text() == "Fixed.\n"
            assert (repo / "a.py").read_text() == "x = 1\n"
            assert "Set x" not in Path(result.stdout_log).read_text()
            assert "test-only" not in Path(result.stdout_log).read_text()
            assert service.get_dispatch(dispatch_id=decision.dispatch_id).input_tokens == 300
            patch = extract_patch(Path(result.job_dir))
            assert patch
        finally:
            os.environ.pop("LEGION_OPENROUTER_API_KEY")


if __name__ == "__main__":
    main()
