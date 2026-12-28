"""Bounded live evaluation on disposable, synthetic repositories only."""

import argparse
import json
import subprocess
import tempfile
import time
import uuid
from pathlib import Path

from legion.config import load_config, resolve_state_dir
from legion.domain.models import Privacy, Provider, RouteRequest, Sensitivity, SystemClock, TaskKind
from legion.service import LegionService
from legion.worker.pi_policy import MODELS, SDK
from legion.worker.pi_review import digest

FILES = {
    "AGENTS.md": "Keep public names stable. Do not change checks.py.\n",
    "calc.py": "def total(values):\n    return sum(values) + 1\n",
    "api.py": "from calc import total\n\ndef result(values):\n    return total(values)\n",
    "checks.py": "from api import result\nassert result([]) == 0\nassert result([2, 3]) == 5\n",
    "notes.md": "The API accepts lists of numbers. Empty lists must return zero.\n",
}
TASKS = {
    "fix": ("Fix the total bug. Read api.py and calc.py. Run the assigned check.", ["calc.py"]),
    "feature": (
        "Fix total and add an optional scale parameter to result and total. Keep the default 1.",
        ["api.py", "calc.py"],
    ),
    "tests": (
        "Create test_calc.py with unittest cases that expose the existing bug for empty and nonempty lists.",
        ["test_calc.py"],
    ),
    "refactor": (
        "Extract a helper in calc.py and preserve all current results, including the offset.",
        ["calc.py"],
    ),
    "review": (
        "Locate the bug by following result through both files. Cite the supplied notes.",
        [],
    ),
    "design": (
        "Use notes.md to assess the API contract. Include migration and risk in your observations.",
        [],
    ),
}
GATES = {
    "fix": "python3 checks.py",
    "feature": "python3 checks.py && python3 -c 'from api import result; assert result([3], 2) == 6'",
    "tests": "python3 -c 'import unittest, test_calc; r=unittest.TextTestRunner().run(unittest.defaultTestLoader.loadTestsFromModule(test_calc)); assert len(r.failures)>=2 and not r.errors'",
    "refactor": "python3 -c 'from api import result; assert result([])==1 and result([2,3])==6'",
}


def evaluate(model: str, case: str, turns: int) -> dict:
    task, owned = TASKS[case]
    review = not owned
    if review and model == "prime":
        raise ValueError("Prime only supports implementation")
    with tempfile.TemporaryDirectory() as tmp:
        repo = Path(tmp)
        for file, content in FILES.items():
            (repo / file).write_text(content)
        for args in (
            ["init", "-q"],
            ["add", "."],
            ["-c", "user.name=Fixture", "-c", "user.email=fixture@example.com", "commit", "-qm", "base"],
        ):
            subprocess.run(["git", *args], cwd=repo, check=True)
        service = LegionService(config=load_config(), state_dir=resolve_state_dir(), clock=SystemClock())
        route = service.route(
            RouteRequest(
                "pi-eval",
                case,
                uuid.uuid4().hex,
                TaskKind.CODE_REVIEW if review else TaskKind.IMPLEMENTATION,
                Sensitivity.NONSENSITIVE,
                author_provider=Provider.PRIME if review else None,
                pi_model=model if model != "prime" else None,
                repo=str(repo) if review else None,
                pi_reads=("api.py", "calc.py", "notes.md") if review else (),
                pi_task_digest=digest(task.encode()) if review else None,
                privacy=Privacy.PUBLIC,
            )
        )
        if not route.dispatch_id or not route.selected:
            raise RuntimeError("No eligible fixture dispatch")
        start = time.monotonic()
        result = service.run_worker_dispatch(
            repo_root=repo,
            dispatch_id=route.dispatch_id,
            provider="prime" if model == "prime" else "pi",
            mode="review" if review else "implement",
            task=task,
            owned_paths=owned,
            locked_test_paths=[] if review else ["checks.py"],
            read_paths=["api.py", "calc.py", "notes.md"] if model != "prime" else [],
            gate_cmd=GATES.get(case),
            max_turns=turns,
            timeout_sec=120,
            on_zero="defer" if review else "accept",
        )
        success = result.exit_code == 0
        if success and review:
            try:
                report = json.loads(Path(result.report_path).read_text())
                success = report["dispatch_id"] == route.dispatch_id and bool(report["evidence"])
                if success and case == "review":
                    success = report["verdict"] == "REQUEST_CHANGES" and any(
                        f["path"] == "calc.py" and f["line"] == 2 for f in report["findings"]
                    )
                if success and case == "design":
                    success = any(e["path"] == "notes.md" and e["observation"] for e in report["evidence"])
            except (OSError, ValueError, KeyError):
                success = False
        elif success:
            success = result.check_result is not None and result.check_result.ok
            if success and result.worktree_path:
                gate = subprocess.run(
                    [
                        "node",
                        "--input-type=module",
                        "-e",
                        "import {verify} from "
                        + json.dumps((SDK / "tools.mjs").as_uri())
                        + "; process.exitCode = verify(process.argv[1]) ? 0 : 1",
                        GATES[case],
                    ],
                    check=False,
                    cwd=result.worktree_path,
                    capture_output=True,
                    timeout=30,
                    env={"PATH": "/usr/bin:/bin", "PYTHONDONTWRITEBYTECODE": "1"},
                )
                success = gate.returncode == 0
        requests = result.diagnostics.get("requests") if result.diagnostics else None
        cost = result.usage.cost_usd if result.usage else None
        return {
            "case": case,
            "model": route.selected.model,
            "success": success,
            "successes_per_100_requests": 100 * int(success) / requests
            if isinstance(requests, int) and requests
            else None,
            "cost_per_success": cost if success else None,
            "seconds": round(time.monotonic() - start, 3),
            "usage": result.usage.to_dict() if result.usage else None,
            "diagnostics": result.diagnostics,
            "report": result.report_path,
        }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=[m.role for m in MODELS] + ["prime"], required=True)
    parser.add_argument("--case", choices=TASKS, default="fix")
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    if not args.live:
        print(json.dumps({"case": args.case, "model": args.model, "budget": 5, "live": False}))
        return
    print(json.dumps(evaluate(args.model, args.case, 5)))


if __name__ == "__main__":
    main()
