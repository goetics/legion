"""Build provider commands without launching a worker."""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from legion.domain.errors import InvalidInputError

WorkerProvider = Literal["prime", "codex", "agy", "pi"]
WorkerMode = Literal["implement", "review"]


@dataclass(frozen=True)
class WorkerCommandSpec:
    provider: WorkerProvider
    mode: WorkerMode
    argv: tuple[str, ...]
    env: dict[str, str]
    stdin_text: str | None
    report_path: Path


def build_worker_prompt(
    task: str,
    *,
    mode: WorkerMode,
    owned_paths: Sequence[str] = (),
    locked_test_paths: Sequence[str] = (),
) -> str:
    task = task.strip()
    if not task:
        raise InvalidInputError("Worker task must be non-empty")
    if mode == "review":
        preamble = (
            "Perform a read-only cold review. Make zero file modifications. "
            "Report prioritized findings with file paths and line numbers."
        )
    elif mode == "implement":
        preamble = (
            "Stay inside the worktree. Edit only these owned paths: "
            f"{', '.join(owned_paths) or 'none'}.\n"
            "Never commit, push, reset, delegate, or weaken checks. "
            f"Never edit locked tests: {', '.join(locked_test_paths) or 'none'}.\n"
            "If a locked test contradicts the spec, return STATUS: CONFLICT with evidence from the spec."
        )
    else:
        raise InvalidInputError(f"Unsupported worker mode: {mode}")
    return f"{preamble}\n\n{task}"


def build_worker_command(
    provider: WorkerProvider,
    *,
    mode: WorkerMode,
    prompt: str,
    report_path: Path,
    model: str | None = None,
    effort: str | None = None,
    gate_cmd: str | None = None,
    max_turns: int = 15,
    timeout_sec: float | None = None,
) -> WorkerCommandSpec:
    env = {"LEGION_WORKER_ACTIVE": "1"}
    stdin_text = None
    if provider == "pi":
        from legion.worker.pi_policy import RUNNER, resolve_model

        selected = resolve_model(model or "")
        if selected.effort != effort:
            raise InvalidInputError("Invalid Pi effort")
        argv = ["node", "--no-global-search-paths", "--no-warnings", "--max-old-space-size=512", str(RUNNER)]
        stdin_text = prompt
    elif provider == "prime":
        if mode != "implement":
            raise InvalidInputError("prime worker only supports implement mode")
        argv = [
            "prime-agent",
            "--mode",
            "json",
            "--autonomous",
            "--autonomous-max-turns",
            str(max_turns),
        ]
        if gate_cmd:
            argv.extend(["--autonomous-gate", gate_cmd])
        argv.append(prompt)
        env["RLM_MAX_DEPTH"] = "0"
    elif provider == "codex":
        sandbox = "workspace-write" if mode == "implement" else "read-only"
        argv = ["codex", "exec", "--ephemeral", "--json", "--sandbox", sandbox, "-o", str(report_path)]
        if model:
            argv.extend(["--model", model])
        if effort:
            argv.extend(["--effort", effort])
        argv.append("-")
        env["GEMINI_CODEX_WORKER"] = "1"
        stdin_text = prompt
    elif provider == "agy":
        agy_mode = "accept-edits" if mode == "implement" else "plan"
        argv = [
            "agy",
            "--output-format",
            "json",
            "--disable-slash-commands",
            "--sandbox",
            "--mode",
            agy_mode,
        ]
        if model:
            argv.extend(["--model", model])
        if effort:
            argv.extend(["--effort", effort])
        if timeout_sec is not None and timeout_sec > 0:
            argv.extend(["--print-timeout", f"{max(1, math.ceil(timeout_sec))}s"])
        argv.append(f"--print={prompt}")
        env["LEGION_AGY_WORKER"] = "1"
    else:
        raise InvalidInputError(f"Unsupported worker provider: {provider}")
    return WorkerCommandSpec(provider, mode, tuple(argv), env, stdin_text, report_path)
