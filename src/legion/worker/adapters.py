"""Build provider commands without launching a worker."""

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from legion.domain.errors import InvalidInputError
from legion.worker.evidence import NO_EVIDENCE, ReviewEvidence

WorkerProvider = Literal["prime", "codex", "agy", "claude"]
WorkerMode = Literal["implement", "review"]

# Claude Code has no sandbox flag. This setting confines Bash and refuses to start without the sandbox.
_CLAUDE_SANDBOX_SETTINGS = json.dumps(
    {
        "sandbox": {
            "enabled": True,
            "failIfUnavailable": True,
            "autoAllowBashIfSandboxed": True,
            "allowUnsandboxedCommands": False,
        }
    }
)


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
    provider: WorkerProvider | None = None,
    evidence: ReviewEvidence = NO_EVIDENCE,
    prompt_guards: Sequence[str] = (),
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
    guards = list(prompt_guards)
    instructions = evidence.instructions()
    if instructions and mode != "review":
        raise InvalidInputError("Attachments require review mode")
    if provider == "agy" and mode == "review":
        git_guard = (
            "Do not read or access .git/* paths (including .git/HEAD); inspect tracked source files only."
        )
        if git_guard not in guards:
            guards.append(git_guard)
        if instructions:
            # Keep the existing .git restriction, including on older installed shims.
            guards[guards.index(git_guard)] = (
                "Do not read or access .git/* paths (including .git/HEAD). "
                "Inspect only tracked source files and the review evidence listed below."
            )
        shell_guard = "Read-only headless environment. Never use Bash, shell commands or terminal tools."
        if shell_guard not in guards:
            guards.append(shell_guard)
    if instructions:
        guards.append(instructions)
    if guards:
        preamble = preamble + "\n" + "\n".join(guards)
    return f"{preamble}\n\n{task}"


def build_worker_command(
    provider: WorkerProvider,
    *,
    mode: WorkerMode,
    prompt: str,
    report_path: Path,
    evidence: ReviewEvidence = NO_EVIDENCE,
    model: str | None = None,
    effort: str | None = None,
    gate_cmd: str | None = None,
    max_turns: int = 15,
    timeout_sec: float | None = None,
) -> WorkerCommandSpec:
    if evidence.paths and mode != "review":
        raise InvalidInputError("Attachments require review mode")
    env = {"LEGION_WORKER_ACTIVE": "1"}
    stdin_text = None
    if provider == "prime":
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
        for image in evidence.screenshots:
            argv.extend(["--image", image])
        if evidence.screenshots:
            argv.append("--")
        argv.append("-")
        env["GEMINI_CODEX_WORKER"] = "1"
        stdin_text = prompt
    elif provider == "agy":
        from legion.worker.capabilities import resolve_effective_effort

        agy_mode = "accept-edits" if mode == "implement" else "plan"
        eff_effort, _ = resolve_effective_effort("agy", model, mode, effort)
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
        if eff_effort:
            argv.extend(["--effort", eff_effort])
        if timeout_sec is not None and timeout_sec > 0:
            argv.extend(["--print-timeout", f"{max(1, math.ceil(timeout_sec))}s"])
        argv.append(f"--print={prompt}")
        env["LEGION_AGY_WORKER"] = "1"
    elif provider == "claude":
        # Omitting the Agent tool prevents delegation. Reviews get no tool that can write or run commands.
        tools = "Bash,Read,Edit,Write,Glob,Grep" if mode == "implement" else "Read,Glob,Grep"
        argv = [
            "claude",
            "--print",
            "--output-format",
            "json",
            "--no-session-persistence",
            "--safe-mode",
            "--tools",
            tools,
            "--permission-mode",
            "acceptEdits" if mode == "implement" else "dontAsk",
            "--permission-prompts",
            "none",
            "--max-turns",
            str(max_turns),
        ]
        if mode == "implement":
            argv.extend(["--settings", _CLAUDE_SANDBOX_SETTINGS])
        if model:
            argv.extend(["--model", model])
        if effort:
            argv.extend(["--effort", effort])
        stdin_text = prompt
    else:
        raise InvalidInputError(f"Unsupported worker provider: {provider}")
    return WorkerCommandSpec(provider, mode, tuple(argv), env, stdin_text, report_path)
