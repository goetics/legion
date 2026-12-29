"""Exercise provider commands and worker jobs with disposable Git repositories."""

import io
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from legion.cli.main import main
from legion.domain.errors import (
    EXIT_EXEC_FAILED,
    EXIT_INVALID_INPUT,
    EXIT_OK,
    EXIT_POLICY_VIOLATION,
    InvalidInputError,
    WorktreePolicyError,
)
from legion.worker import build_worker_command, build_worker_prompt, run_worker
from legion.worktree import extract_patch


def test_worker_prompts() -> None:
    with pytest.raises(InvalidInputError):
        build_worker_prompt(" \n", mode="review")
    prompt = build_worker_prompt(
        "  Fix it  ", mode="implement", owned_paths=["owned.py"], locked_test_paths=["locked.py"]
    )
    assert prompt.endswith("\n\nFix it")
    for instruction in (
        "worktree",
        "owned.py",
        "locked.py",
        "commit",
        "push",
        "reset",
        "delegate",
        "weaken checks",
        "STATUS: CONFLICT",
        "evidence",
    ):
        assert instruction in prompt
    review = build_worker_prompt("Find bugs", mode="review")
    assert "read-only" in review
    assert "prioritized findings" in review
    assert "file paths and line numbers" in review
    assert review.endswith("\n\nFind bugs")


def test_prime_command(tmp_path: Path) -> None:
    report = tmp_path / "report"
    spec = build_worker_command(
        "prime", mode="implement", prompt="task", report_path=report, gate_cmd="make check", max_turns=3
    )
    assert spec.argv == (
        "prime-agent",
        "--mode",
        "json",
        "--autonomous",
        "--autonomous-max-turns",
        "3",
        "--autonomous-gate",
        "make check",
        "task",
    )
    assert spec.env == {"RLM_MAX_DEPTH": "0", "LEGION_WORKER_ACTIVE": "1"}
    assert spec.stdin_text is None
    assert spec.report_path == report
    with pytest.raises(InvalidInputError, match="prime worker only supports implement mode"):
        build_worker_command("prime", mode="review", prompt="task", report_path=report)


@pytest.mark.parametrize(
    ("mode", "sandbox", "agy_mode"),
    [
        ("implement", "workspace-write", "accept-edits"),
        ("review", "read-only", "plan"),
    ],
)
def test_codex_and_agy_commands(tmp_path: Path, mode: str, sandbox: str, agy_mode: str) -> None:
    report = tmp_path / "report"
    codex = build_worker_command(
        "codex", mode=mode, prompt="task", report_path=report, model="model", effort="high"
    )
    assert codex.argv == (
        "codex",
        "exec",
        "--ephemeral",
        "--json",
        "--sandbox",
        sandbox,
        "-o",
        str(report),
        "--model",
        "model",
        "--effort",
        "high",
        "-",
    )
    assert codex.env == {"GEMINI_CODEX_WORKER": "1", "LEGION_WORKER_ACTIVE": "1"}
    assert codex.stdin_text == "task"
    agy = build_worker_command(
        "agy", mode=mode, prompt="task", report_path=report, model="model", effort="high", timeout_sec=9.9
    )
    assert agy.argv == (
        "agy",
        "--output-format",
        "json",
        "--disable-slash-commands",
        "--sandbox",
        "--mode",
        agy_mode,
        "--model",
        "model",
        "--effort",
        "high",
        "--print-timeout",
        "10s",
        "--print=task",
    )
    assert agy.env == {"LEGION_AGY_WORKER": "1", "LEGION_WORKER_ACTIVE": "1"}
    assert agy.stdin_text is None


@pytest.mark.parametrize(
    ("mode", "tools", "permission_mode"),
    [("implement", "Bash,Read,Edit,Write,Glob,Grep", "acceptEdits"), ("review", "Read,Glob,Grep", "dontAsk")],
)
def test_claude_command(tmp_path: Path, mode: str, tools: str, permission_mode: str) -> None:
    spec = build_worker_command(
        "claude",
        mode=mode,
        prompt="task",
        report_path=tmp_path / "report",
        model="model",
        effort="high",
        max_turns=3,
    )
    argv = list(spec.argv)
    if mode == "implement":
        at = argv.index("--settings")
        assert json.loads(argv[at + 1])["sandbox"] == {
            "enabled": True,
            "failIfUnavailable": True,
            "autoAllowBashIfSandboxed": True,
            "allowUnsandboxedCommands": False,
        }
        del argv[at : at + 2]
    assert argv == [
        "claude",
        "--print",
        "--output-format",
        "json",
        "--no-session-persistence",
        "--safe-mode",
        "--tools",
        tools,
        "--permission-mode",
        permission_mode,
        "--permission-prompts",
        "none",
        "--max-turns",
        "3",
        "--model",
        "model",
        "--effort",
        "high",
    ]
    assert spec.env == {"LEGION_WORKER_ACTIVE": "1"}
    assert spec.stdin_text == "task"


@pytest.mark.parametrize("marker", ["LEGION_WORKER_ACTIVE", "GEMINI_CODEX_WORKER", "LEGION_AGY_WORKER"])
def test_nested_worker(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, marker: str) -> None:
    monkeypatch.setenv(marker, "1")
    with pytest.raises(InvalidInputError, match="Nested worker execution refused"):
        run_worker(tmp_path, tmp_path / "state", "codex", "review", "task")


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True, text=True).stdout.strip()


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    for marker in ("LEGION_WORKER_ACTIVE", "GEMINI_CODEX_WORKER", "LEGION_AGY_WORKER"):
        monkeypatch.delenv(marker, raising=False)
    config = tmp_path / "config.toml"
    config.write_text("""[approvals]
providers=["google","openai","prime-intellect","anthropic"]
models=["gemini-4-helium","gpt-6.2-sol","intellect-4","claude-sonnet-5.6"]
[adapters.agy]
default_model="gemini-4-helium"
[adapters.codex]
default_model="gpt-6.2-sol"
[adapters.prime]
default_model="intellect-4"
[adapters.claude]
enabled=true
default_model="claude-sonnet-5.6"
""")
    monkeypatch.setenv("LEGION_CONFIG", str(config))
    root = tmp_path / "repo"
    root.mkdir()
    _git(root, "init", "-q")
    _git(root, "config", "user.name", "Test")
    _git(root, "config", "user.email", "test@example.invalid")
    _git(root, "config", "commit.gpgsign", "false")
    (root / "owned.py").write_text("value = 1\n")
    (root / "locked.py").write_text("assert True\n")
    _git(root, "add", ".")
    _git(root, "commit", "-qm", "base")
    monkeypatch.setenv("PATH", str(tmp_path), prepend=os.pathsep)
    monkeypatch.setattr(sys, "stdin", io.StringIO("Update value\n"))
    return root


def _fake(repo: Path, binary: str, body: str) -> None:
    script = repo.parent / binary
    script.write_text(
        f"#!{sys.executable}\n"
        "import os, sys\n"
        "from pathlib import Path\n"
        "assert os.environ['LEGION_WORKER_ACTIVE'] == '1'\n"
        "assert os.getpid() == os.getsid(0)\n"
        "print(Path.cwd(), file=sys.stderr)\n" + body
    )
    script.chmod(0o700)


def _cli(repo: Path, provider: str, mode: str = "implement") -> list[str]:
    args = [
        "worker",
        "run",
        "--provider",
        provider,
        "--mode",
        mode,
        "--repo",
        str(repo),
        "--state-dir",
        str(repo.parent / "state"),
        "--json",
    ]
    args.extend(["--author-model", "intellect-4", "--no-shell-required"])
    if mode == "implement":
        args.extend(["--owned", "owned.py", "--locked-test", "locked.py"])
    return args


@pytest.mark.parametrize(
    ("provider", "binary"),
    [("codex", "codex"), ("agy", "agy"), ("prime", "prime-agent"), ("claude", "claude")],
)
def test_owned_edit(repo: Path, capsys: pytest.CaptureFixture[str], provider: str, binary: str) -> None:
    _fake(
        repo,
        binary,
        """
args = sys.argv[1:]
if args[-1] == "-":
    assert os.environ["GEMINI_CODEX_WORKER"] == "1"
    prompt = sys.stdin.read()
    Path(args[args.index("-o") + 1]).write_text("codex report")
elif args[-1].startswith("--print="):
    assert os.environ["LEGION_AGY_WORKER"] == "1"
    prompt = args[-1].removeprefix("--print=")
elif "--safe-mode" in args:
    prompt = sys.stdin.read()
else:
    assert os.environ["RLM_MAX_DEPTH"] == "0"
    assert "--mode" in args and args[args.index("--mode") + 1] == "json"
    prompt = args[-1]
assert "owned.py" in prompt and "locked.py" in prompt and prompt.endswith("Update value")
Path("owned.py").write_text("value = 2\\n")
print("worker output")
""",
    )
    assert main(_cli(repo, provider)) == EXIT_OK
    result = json.loads(capsys.readouterr().out)
    job = Path(result["job_dir"])
    assert result["exit_code"] == 0
    assert result["check_result"]["ok"]
    assert result["base_head"] == _git(repo, "rev-parse", "HEAD")
    assert (job / "meta/exit").read_text().strip() == "0"
    assert Path(result["stderr_log"]).read_text().strip() == result["worktree_path"]
    assert Path(result["stdout_log"]).read_text() == "worker output\n"
    expected = "codex report" if provider == "codex" else "worker output\n"
    assert Path(result["report_path"]).read_text() == expected
    assert extract_patch(job).touched_paths == ("owned.py",)
    assert not _git(repo, "status", "--porcelain")


def test_locked_test_violation(repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _fake(repo, "agy", 'Path("locked.py").write_text("assert False\\n")\n')
    assert main(_cli(repo, "agy")) == EXIT_POLICY_VIOLATION
    result = json.loads(capsys.readouterr().out)
    assert result["exit_code"] == 0
    assert not result["check_result"]["ok"]
    assert any(v["code"] == "LOCKED_TEST_MODIFIED" for v in result["check_result"]["violations"])
    assert (Path(result["job_dir"]) / "wt/locked.py").read_text() == "assert False\n"


@pytest.mark.parametrize(("body", "exit_code"), [("sys.exit(7)\n", 7), ("", None)])
def test_exec_failure(
    repo: Path, capsys: pytest.CaptureFixture[str], body: str, exit_code: int | None
) -> None:
    if body:
        _fake(repo, "prime-agent", body)
    else:
        binary = repo.parent / "prime-agent"
        binary.write_text("#!/missing/interpreter\n")
        binary.chmod(0o700)
    assert main(_cli(repo, "prime")) == EXIT_EXEC_FAILED
    result = json.loads(capsys.readouterr().out)
    assert result["exit_code"] == exit_code
    assert bool(result["spawn_error"]) == (exit_code is None)
    assert not result["check_result"]["ok"]
    assert any(v["code"] == "WORKER_NONZERO_EXIT" for v in result["check_result"]["violations"])
    with pytest.raises(WorktreePolicyError):
        extract_patch(Path(result["job_dir"]))


def test_review(repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _fake(
        repo,
        "agy",
        """
assert "--sandbox" in sys.argv
assert sys.argv[sys.argv.index("--mode") + 1] == "plan"
assert sys.argv[-1].startswith("--print=")
prompt = sys.argv[-1].removeprefix("--print=")
assert "read-only" in prompt and prompt.endswith("Review this")
print("findings")
""",
    )
    task_file = repo.parent / "task"
    task_file.write_text("Review this")
    assert main([*_cli(repo, "agy", "review"), "--task-file", str(task_file)]) == EXIT_OK
    result = json.loads(capsys.readouterr().out)
    assert result["worktree_path"] is None
    assert result["check_result"] is None
    assert Path(result["stderr_log"]).read_text().strip() == str(repo)
    assert Path(result["report_path"]).read_text() == "findings\n"
    assert Path(result["job_dir"]).parent.name == "worker_reviews"
    assert not (repo.parent / "state/worktree_jobs").exists()
    assert not _git(repo, "status", "--porcelain")


def test_timeout_reaps_group(repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _fake(
        repo,
        "codex",
        """
import signal, subprocess, time
signal.signal(signal.SIGTERM, signal.SIG_IGN)
child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
print(child.pid, flush=True)
time.sleep(60)
""",
    )
    assert main([*_cli(repo, "codex"), "--timeout-sec", "0.5"]) == EXIT_EXEC_FAILED
    result = json.loads(capsys.readouterr().out)
    assert result["timed_out"]
    pid = int(Path(result["stdout_log"]).read_text())
    status = Path(f"/proc/{pid}/status")
    if status.exists():
        assert "State:\tZ" in status.read_text()


def test_run_worker(repo: Path) -> None:
    _fake(repo, "prime-agent", 'Path("owned.py").write_text("value = 3\\n")\n')
    result = run_worker(
        repo,
        repo.parent / "state",
        "prime",
        "implement",
        "Update value",
        owned_paths=["owned.py"],
        job_id="edit",
    )
    assert result.job_id == "edit"
    assert result.exit_code == 0
    assert result.check_result is not None
    assert result.check_result.ok
    assert extract_patch(Path(result.job_dir)).touched_paths == ("owned.py",)


def test_review_requires_external_state(repo: Path) -> None:
    _fake(repo, "agy", "sys.exit(1)\n")
    with pytest.raises(InvalidInputError, match="outside the repository"):
        run_worker(repo, repo / "state", "agy", "review", "Review")
    assert not (repo / "state").exists()


def test_invalid_inputs(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PATH", str(repo.parent))
    state = repo.parent / "state"
    for options in ({"timeout_sec": 0}, {"max_turns": 0}, {}):
        with pytest.raises(InvalidInputError):
            run_worker(repo, state, "agy", "review", "task", **options)
    assert not state.exists()
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    assert main(_cli(repo, "agy", "review")) == EXIT_INVALID_INPUT


def test_subsecond_agy_timeout(tmp_path: Path) -> None:
    spec = build_worker_command(
        "agy",
        mode="review",
        prompt="Review",
        report_path=tmp_path / "r.txt",
        timeout_sec=0.5,
    )
    assert spec.argv[spec.argv.index("--print-timeout") + 1] == "1s"


def test_parse_worker_output_schemas() -> None:
    from legion.worker import parse_worker_output

    codex_ndjson = (
        '{"type":"thread.started","thread_id":"t1"}\n'
        '{"type":"turn.completed","usage":{"input_tokens":100,"cached_input_tokens":40,'
        '"output_tokens":10,"reasoning_output_tokens":3}}\n'
        '{"type":"turn.completed","usage":{"input_tokens":200,"cached_input_tokens":100,'
        '"output_tokens":20,"reasoning_output_tokens":7}}\n'
    )
    codex_parsed = parse_worker_output("codex", codex_ndjson)
    assert codex_parsed.usage is not None
    assert codex_parsed.usage.input_tokens == 300
    assert codex_parsed.usage.cached_input_tokens == 140
    assert codex_parsed.usage.output_tokens == 30
    assert codex_parsed.usage.reasoning_tokens == 10
    assert codex_parsed.usage.total_tokens == 330
    assert codex_parsed.report_text is None

    agy_json = json.dumps(
        {
            "conversation_id": "c1",
            "status": "SUCCESS",
            "response": "Clean review\n",
            "usage": {
                "input_tokens": 15763,
                "output_tokens": 18,
                "thinking_tokens": 16,
                "cache_read_tokens": 500,
                "total_tokens": 15781,
            },
        }
    )
    agy_parsed = parse_worker_output("agy", agy_json)
    assert agy_parsed.usage is not None
    assert agy_parsed.usage.input_tokens == 15763
    assert agy_parsed.usage.cached_input_tokens == 500
    assert agy_parsed.usage.output_tokens == 18
    assert agy_parsed.usage.reasoning_tokens == 16
    assert agy_parsed.usage.total_tokens == 15781
    assert agy_parsed.report_text == "Clean review\n"

    prime_ndjson = "\n".join(
        [
            '{"type":"session","version":3}',
            json.dumps(
                {
                    "type": "turn_end",
                    "message": {
                        "role": "assistant",
                        "responseId": "r1",
                        "content": [{"type": "text", "text": "Step 1"}],
                        "usage": {
                            "input": 1000,
                            "output": 50,
                            "cacheRead": 200,
                            "totalTokens": 1050,
                            "cost": {"total": 0.0},
                        },
                    },
                }
            ),
            # Duplicate responseId should not be double-counted
            json.dumps(
                {
                    "type": "turn_end",
                    "message": {
                        "role": "assistant",
                        "responseId": "r1",
                        "content": [{"type": "text", "text": "Step 1"}],
                        "usage": {
                            "input": 1000,
                            "output": 50,
                            "cacheRead": 200,
                            "totalTokens": 1050,
                            "cost": {"total": 0.0},
                        },
                    },
                }
            ),
            json.dumps(
                {
                    "type": "turn_end",
                    "message": {
                        "role": "assistant",
                        "responseId": "r2",
                        "content": [{"type": "text", "text": "Final summary"}],
                        "usage": {
                            "input": 1200,
                            "output": 70,
                            "cacheRead": 300,
                            "totalTokens": 1270,
                            "cost": {"total": 0.002},
                        },
                    },
                }
            ),
        ]
    )
    prime_parsed = parse_worker_output("prime", prime_ndjson)
    assert prime_parsed.usage is not None
    assert prime_parsed.usage.input_tokens == 2200
    assert prime_parsed.usage.cached_input_tokens == 500
    assert prime_parsed.usage.output_tokens == 120
    assert prime_parsed.usage.reasoning_tokens is None
    assert prime_parsed.usage.total_tokens == 2320
    assert prime_parsed.usage.cost_usd == 0.002
    assert prime_parsed.report_text == "Final summary"

    assert parse_worker_output("agy", "plain text").usage is None
    assert parse_worker_output("codex", "not json").usage is None
    assert parse_worker_output("prime", "not json").usage is None


def test_worker_run_with_dispatch_records_tokens(repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    state = repo.parent / "state"
    shims = repo.parent / "shims.d"
    shims.mkdir()
    (shims / "0123456789abcdef.toml").write_text("""schema_version = 1
signature = "0123456789abcdef"
provider="prime"
model="intellect-4"
default_max_turns=19
""")
    # Route a nonsensitive implementation task -> PRIME dispatch
    rc = main(
        [
            "route",
            "--state-dir",
            str(state),
            "--campaign-id",
            "camp-tok",
            "--task-id",
            "slice-1",
            "--attempt-id",
            "att-1",
            "--kind",
            "IMPLEMENTATION",
            "--sensitivity",
            "nonsensitive",
            "--json",
        ]
    )
    assert rc == EXIT_OK
    route_out = json.loads(capsys.readouterr().out)
    dispatch_id = route_out["dispatch_id"]
    assert route_out["selected"]["provider"] == "prime"

    _fake(
        repo,
        "prime-agent",
        """
import json
assert sys.argv[sys.argv.index("--autonomous-max-turns")+1]=="19"
Path("owned.py").write_text("value = 99\\n")
print(json.dumps({
    "type": "turn_end",
    "message": {
        "role": "assistant",
        "responseId": "resp-1",
        "content": [{"type": "text", "text": "Implemented value=99"}],
        "usage": {
            "input": 4000,
            "output": 120,
            "cacheRead": 500,
            "totalTokens": 4120,
            "cost": {"total": 0.0}
        }
    }
}))
""",
    )
    rc_run = main([*_cli(repo, "prime"), "--dispatch-id", dispatch_id])
    assert rc_run == EXIT_OK
    run_out = json.loads(capsys.readouterr().out)
    assert run_out["dispatch_id"] == dispatch_id
    assert run_out["usage"] == {
        "input_tokens": 4000,
        "cached_input_tokens": 500,
        "output_tokens": 120,
        "reasoning_tokens": None,
        "total_tokens": 4120,
        "cost_usd": 0.0,
    }
    assert Path(run_out["report_path"]).read_text() == "Implemented value=99"
    assert (Path(run_out["job_dir"]) / "usage.json").exists()

    # Now call `legion record --event attempt --dispatch-id <id>` and verify tokens auto-fill!
    rc_rec = main(
        [
            "record",
            "--state-dir",
            str(state),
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
    capsys.readouterr()

    attempts = [
        json.loads(line)
        for line in (state / "telemetry" / "attempts.jsonl").read_text().splitlines()
        if line.strip()
    ]
    assert len(attempts) == 1
    assert attempts[0]["input_tokens"] == 4000
    assert attempts[0]["cached_input_tokens"] == 500
    assert attempts[0]["output_tokens"] == 120
    assert attempts[0]["total_tokens"] == 4120
    assert attempts[0]["cost_usd"] == 0.0
    assert attempts[0]["outcome"] == "ACCEPTED"


def test_worker_run_dispatch_provider_mismatch(repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    state = repo.parent / "state"
    assert (
        main(
            [
                "route",
                "--state-dir",
                str(state),
                "--campaign-id",
                "camp-mis",
                "--task-id",
                "slice-1",
                "--attempt-id",
                "att-1",
                "--kind",
                "IMPLEMENTATION",
                "--sensitivity",
                "nonsensitive",
                "--json",
            ]
        )
        == EXIT_OK
    )
    dispatch_id = json.loads(capsys.readouterr().out)["dispatch_id"]
    _fake(repo, "codex", "print('ok')\n")
    rc = main([*_cli(repo, "codex"), "--dispatch-id", dispatch_id])
    assert rc == EXIT_INVALID_INPUT


def _claude_result(**fields: object) -> str:
    return json.dumps({"type": "result", "subtype": "success", "is_error": False, **fields})


def test_parse_claude_output() -> None:
    from legion.worker import parse_worker_output

    usage = {
        "input_tokens": 10,
        "cache_creation_input_tokens": 200,
        "cache_read_input_tokens": 790,
        "output_tokens": 50,
        "output_tokens_details": {"thinking_tokens": 20},
    }
    parsed = parse_worker_output("claude", _claude_result(result="Done", usage=usage, total_cost_usd=0.01))
    assert parsed.report_text == "Done"
    assert parsed.usage is not None
    assert parsed.usage.to_dict() == {
        "input_tokens": 1000,
        "cached_input_tokens": 790,
        "output_tokens": 50,
        "reasoning_tokens": 20,
        "total_tokens": 1050,
        "cost_usd": 0.01,
    }

    # A run that stops at the turn limit has usage but no result text.
    stopped = parse_worker_output(
        "claude", _claude_result(subtype="error_max_turns", is_error=True, usage=usage)
    )
    assert stopped.report_text == "Claude stopped without a report: error_max_turns"
    assert stopped.usage is not None
    assert stopped.usage.total_tokens == 1050

    no_usage = parse_worker_output("claude", _claude_result(result="Done"))
    assert no_usage.report_text == "Done"
    assert no_usage.usage is None
    assert parse_worker_output("claude", "not json").usage is None


def test_claude_usage_can_be_recorded_and_reported(repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    payload = _claude_result(
        result="Reviewed",
        usage={"input_tokens": 100, "cache_read_input_tokens": 300, "output_tokens": 40},
        total_cost_usd=0.02,
    )
    _fake(repo, "claude", f"print({payload!r})\n")
    assert main(_cli(repo, "claude", "review")) == EXIT_OK
    result = json.loads(capsys.readouterr().out)
    assert Path(result["report_path"]).read_text() == "Reviewed"
    usage = json.loads((Path(result["job_dir"]) / "usage.json").read_text())
    state = ["--state-dir", str(repo.parent / "state"), "--json"]
    ids = ["--campaign-id", "c", "--task-id", "t", "--attempt-id", "a", "--kind", "CODE_REVIEW"]
    tokens = [
        arg
        for key in ("input_tokens", "cached_input_tokens", "output_tokens", "total_tokens", "cost_usd")
        for arg in (f"--{key.replace('_', '-')}", str(usage[key]))
    ]
    attempt = ["--provider", "anthropic", "--model", "anthropic/claude", "--outcome", "ACCEPTED"]
    assert main(["record", "--event", "attempt", *ids, *attempt, *tokens, *state]) == EXIT_OK
    capsys.readouterr()
    assert main(["report", "--provider", "anthropic", *state]) == EXIT_OK
    report = capsys.readouterr().out
    assert '"cache_hit_rate": 0.75' in report
    assert '"total_tokens": 440' in report


def test_routing_never_resolves_to_anthropic() -> None:
    from legion.config import LegionConfig
    from legion.domain.models import AssuranceTier, Provider, TaskKind

    with pytest.raises(InvalidInputError, match="does not select anthropic"):
        LegionConfig().resolve_model(Provider.ANTHROPIC, TaskKind.IMPLEMENTATION, AssuranceTier.STANDARD)


@pytest.mark.parametrize(
    ("args", "reason"), [(["--model", "gpt-6.2-sol"], "MANDATORY_PROHIBITION"), ([], "MODEL_UNRESOLVED")]
)
def test_legacy_worker_fails_before_spawn(
    repo: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    args: list[str],
    reason: str,
) -> None:
    config = repo.parent / "legacy.toml"
    config.write_text('[mandatory]\nprohibitions=["gpt-6.2-sol"]\n')
    monkeypatch.setattr(
        sys.modules["legion.cli.main"], "run_worker", lambda **kw: pytest.fail("unexpected spawn")
    )
    assert main([*_cli(repo, "codex", "review"), "--config", str(config), *args]) == EXIT_INVALID_INPUT
    captured = capsys.readouterr()
    assert reason in captured.out + captured.err


def test_configured_worker_binary_and_shim(repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    config = repo.parent / "config.toml"
    with config.open("a") as stream:
        stream.write(f'executable = "{repo.parent / "custom-claude"}"\ndefault_max_turns = 17\n')
    shims = repo.parent / "shims.d"
    shims.mkdir()
    (shims / "0123456789abcdef.toml").write_text("""schema_version = 1
signature = "0123456789abcdef"
provider="claude"
mode="review"
supported_efforts=[]
prompt_guards=["Read only tracked files."]
default_max_turns=23
""")
    _fake(
        repo,
        "custom-claude",
        """assert "Read only tracked files." in sys.stdin.read()
assert "--effort" not in sys.argv
assert sys.argv[sys.argv.index("--max-turns")+1]=="23"
print("ok")
""",
    )
    assert main([*_cli(repo, "claude", "review"), "--effort", "high"]) == EXIT_OK
    assert json.loads(capsys.readouterr().out)["exit_code"] == 0
