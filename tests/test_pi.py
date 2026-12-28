"""Public admission, policy inheritance and worker boundary controls."""

import json
import subprocess
from pathlib import Path

import pytest

from legion.cli.main import main
from legion.domain.models import Privacy
from legion.worker.pi_policy import MODELS, eligibility


def endpoint():
    model = MODELS[2]
    return {
        "model_id": model.id,
        "tag": model.tag,
        "status": 0,
        "pricing": {"prompt": "0", "completion": "0"},
        "supported_parameters": ["tools", "max_tokens", "reasoning", "temperature", "top_p"],
        "context_length": 1000000,
        "max_completion_tokens": 65536,
    }


def test_public_eligibility():
    model = MODELS[2]
    assert eligibility(model, endpoint(), Privacy.PUBLIC) is None
    for privacy in (Privacy.PRIVATE, Privacy.RESTRICTED, Privacy.LOCAL_ONLY):
        assert eligibility(model, endpoint(), privacy) == "privacy_ineligible"


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        ({"tag": "other"}, "endpoint_mismatch"),
        ({"pricing": {"prompt": "0", "completion": "0.1"}}, "paid_endpoint"),
        ({"pricing": {"prompt": "0"}}, "paid_endpoint"),
        ({"status": -5}, "unavailable"),
        ({"supported_parameters": ["reasoning", "max_tokens"]}, "unsupported_tools"),
        ({"context_length": 10}, "unsupported_config"),
    ],
)
def test_endpoint_rejections(change, expected):
    assert eligibility(MODELS[2], endpoint() | change, Privacy.PUBLIC) == expected


def route(state, *extra):
    return main(
        [
            "--state-dir",
            str(state),
            "--json",
            "route",
            "--campaign-id",
            "pi-test",
            "--task-id",
            "task",
            "--attempt-id",
            "1",
            "--sensitivity",
            "nonsensitive",
            "--kind",
            "IMPLEMENTATION",
            "--pi-model",
            MODELS[2].id,
            *extra,
        ]
    )


def test_explicit_dispatch_only(tmp_path, capsys, pi_catalog):
    assert route(tmp_path) == 3
    assert "privacy_ineligible" in capsys.readouterr().out
    assert route(tmp_path, "--privacy", "public") == 0
    result = json.loads(capsys.readouterr().out)
    assert result["selected"]["model"] == MODELS[2].id
    dispatch = result["dispatch_id"]
    assert route(tmp_path, "--privacy", "public", "--pi-model", MODELS[1].id) == 2
    assert main(["--state-dir", str(tmp_path), "exec", "--dispatch-id", dispatch, "--", "node"]) == 2
    assert (
        main(
            [
                "--state-dir",
                str(tmp_path),
                "worker",
                "run",
                "--provider",
                "pi",
                "--dispatch-id",
                dispatch,
                "--mode",
                "implement",
                "--model",
                MODELS[0].id,
                "--task-file",
                str(Path(__file__)),
                "--owned",
                "x",
                "--gate",
                "true",
            ]
        )
        == 2
    )


def test_no_relaxation(tmp_path, capsys):
    config = tmp_path / "config.toml"
    config.write_text('[privacy]\ndefault = "restricted"\n')
    assert route(tmp_path, "--privacy", "public", "--config", str(config)) == 3
    assert route(tmp_path, "--privacy", "public", "--sensitivity", "local_only") == 3
    assert (
        route(tmp_path, "--privacy", "public", "--kind", "CODE_REVIEW", "--author-provider", "openrouter")
        == 3
    )
    assert route(tmp_path, "--privacy", "public", "--pi-model", MODELS[2].id.removesuffix(":free")) == 2
    assert "privacy_ineligible" in capsys.readouterr().out


def test_no_bare_pi(tmp_path):
    assert (
        main(
            [
                "--state-dir",
                str(tmp_path),
                "worker",
                "run",
                "--provider",
                "pi",
                "--mode",
                "review",
                "--task-file",
                str(Path(__file__)),
            ]
        )
        == 2
    )


def test_guarded_execution(tmp_path, monkeypatch, capsys, pi_catalog):
    from legion.worker import pi_policy

    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "a.py").write_text("x = 1\n")
    (repo / "AGENTS.md").write_text("Avoid changing tests.\n")
    for command in (
        ["init", "-q"],
        ["add", "."],
        ["-c", "user.email=test@example.com", "-c", "user.name=Test", "commit", "-qm", "base"],
    ):
        subprocess.run(["git", *command], cwd=repo, check=True)
    state = tmp_path / "state"
    assert route(state, "--privacy", "public") == 0
    dispatch = json.loads(capsys.readouterr().out)["dispatch_id"]
    monkeypatch.setattr(pi_policy, "fetch_endpoint", lambda model: endpoint())
    original = pi_policy.prepare

    def missing_after_route(**kwargs):
        monkeypatch.setattr(pi_policy, "RUNNER", tmp_path / "absent.mjs")
        return original(**kwargs)

    monkeypatch.setattr(pi_policy, "prepare", missing_after_route)
    monkeypatch.setenv("OPENROUTER_API_KEY", "fixture-key")
    assert (
        main(
            [
                "--state-dir",
                str(state),
                "--json",
                "worker",
                "run",
                "--provider",
                "pi",
                "--mode",
                "implement",
                "--dispatch-id",
                dispatch,
                "--repo",
                str(repo),
                "--owned",
                "a.py",
                "--gate",
                "true",
                "--task-file",
                str(repo / "AGENTS.md"),
                "--timeout-sec",
                "5",
            ]
        )
        == 6
    )
    result = json.loads(capsys.readouterr().out)
    assert result["diagnostics"]["error"] == "missing_sdk"
    assert result["diagnostics"]["preflight"]
    assert result["recorded_event_id"] is None
    assert not result["check_result"]["ok"]
    assert (repo / "a.py").read_text() == "x = 1\n"
    assert "fixture-key" not in Path(result["stdout_log"]).read_text()
