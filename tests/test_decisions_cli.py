from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from legion.cli.main import main as legion_main
from legion.decisions.cli_helpers import execute_decide_command
from legion.decisions.types import GEMINI_DECISION_2_SNAPSHOT_ID, SensitivityError
from legion.domain.errors import EXIT_NO_ELIGIBLE_PROVIDER, EXIT_OK
from legion.domain.models import Sensitivity

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "openrouter_gd2_batch_response.json"


class _FakeTransport:
    def __init__(self, body: str) -> None:
        self.body = body
        self.calls: list[dict[str, Any]] = []

    def post_json(
        self,
        url: str,
        *,
        headers: Mapping[str, str],
        payload: Mapping[str, object],
        timeout_sec: float,
    ) -> tuple[int, str]:
        self.calls.append({"url": url, "payload": dict(payload), "timeout_sec": timeout_sec})
        return 200, self.body


def _write_questions_file(path: Path) -> Path:
    spec = {
        "nouls": {
            "is_green": {
                "instructions": "Determine whether the test run succeeded.",
                "true_criteria": "exit_code is 0 and tests_failed is 0.",
                "false_criteria": "exit_code is non-zero or any test failed.",
            }
        },
        "choices": {
            "next_action": {
                "instructions": "Select the next workflow action.",
                "options": {
                    "merge": "All tests passed cleanly.",
                    "retry": "Tests failed and need a retry.",
                    "other": "None of the above.",
                },
            }
        },
        "scores": {
            "readiness": {
                "instructions": "Rate merge readiness from low to high.",
                "levels": ["not_ready", "needs_review", "ready"],
            }
        },
    }
    path.write_text(json.dumps(spec), encoding="utf-8")
    return path


def _write_calibrated_traces(path: Path) -> Path:
    buckets = [(0.05, 1), (0.15, 3), (0.50, 10), (0.85, 17), (0.95, 19)]
    lines = [
        json.dumps({"probability": prob, "label": 1 if i < positives else 0})
        for prob, positives in buckets
        for i in range(20)
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_legion_calibrate_and_decide_end_to_end_offline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    questions_path = _write_questions_file(tmp_path / "questions.json")
    traces_path = _write_calibrated_traces(tmp_path / "traces.jsonl")
    out_dir = tmp_path / "lockfiles"

    # 1. Calibrate directly via `legion calibrate --questions ...`
    cal_code = legion_main(
        [
            "calibrate",
            "--traces",
            str(traces_path),
            "--route-id",
            "merge-gate",
            "--questions",
            str(questions_path),
            "--out-dir",
            str(out_dir),
            "--choice-tau-confidence",
            "0.85",
            "--score-tau-confidence",
            "0.50",
            "--json",
        ]
    )
    assert cal_code == EXIT_OK
    cal_out = json.loads(capsys.readouterr().out)
    lockfile_path = Path(cal_out["lockfile_path"])
    assert lockfile_path.exists()

    # 2. Run gated decision with the generated lockfile against the verified fixture.
    fixture = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    transport = _FakeTransport(body=json.dumps(fixture["response"]))
    monkeypatch.setenv("LEGION_OPENROUTER_API_KEY", "sk-or-cli-test-key")

    result = execute_decide_command(
        route_id="merge-gate",
        questions_path=questions_path,
        state_file=None,
        state_json='{"exit_code": 0, "tests_passed": 12, "tests_failed": 0}',
        lockfile_path=lockfile_path,
        raw_mode=False,
        sensitivity=Sensitivity.NONSENSITIVE,
        timeout_sec=5.0,
        telemetry_path=tmp_path / "telemetry" / "decisions.jsonl",
        transport=transport,
    )
    assert result["calibrated"] is True
    assert result["model_version_id"] == GEMINI_DECISION_2_SNAPSHOT_ID
    assert result["gates"]["nouls"]["is_green"]["outcome"] == "ACCEPT"
    assert result["gates"]["choices"]["next_action"]["outcome"] == "ACCEPT"
    assert result["gates"]["choices"]["next_action"]["handler"] == "merge"
    assert result["gates"]["scores"]["readiness"]["outcome"] == "ACCEPT"


def test_legion_decide_cli_blocks_local_only_sensitivity(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    questions_path = _write_questions_file(tmp_path / "questions.json")
    code = legion_main(
        [
            "--state-dir",
            str(tmp_path / "state"),
            "decide",
            "--route-id",
            "private-route",
            "--questions",
            str(questions_path),
            "--state-json",
            '{"secret": "do-not-egress"}',
            "--raw",
            "--sensitivity",
            "local_only",
            "--json",
        ]
    )
    assert code == EXIT_NO_ELIGIBLE_PROVIDER
    err = json.loads(capsys.readouterr().out)
    assert err["error"]["code"] == "SENSITIVITY_VIOLATION"


def test_execute_decide_raw_mode_marks_uncalibrated(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    questions_path = _write_questions_file(tmp_path / "questions.json")
    fixture = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    transport = _FakeTransport(body=json.dumps(fixture["response"]))
    monkeypatch.setenv("LEGION_OPENROUTER_API_KEY", "sk-or-cli-test-key")

    result = execute_decide_command(
        route_id="collect-traces",
        questions_path=questions_path,
        state_file=None,
        state_json='{"exit_code": 0}',
        lockfile_path=None,
        raw_mode=True,
        sensitivity=Sensitivity.IN_HOUSE,
        timeout_sec=5.0,
        telemetry_path=tmp_path / "telemetry" / "decisions.jsonl",
        transport=transport,
    )
    assert result["calibrated"] is False
    assert result["gates"] is None
    assert result["input_tokens"] == 249


def test_execute_decide_local_only_raises_sensitivity_error(tmp_path: Path) -> None:
    questions_path = _write_questions_file(tmp_path / "questions.json")
    with pytest.raises(SensitivityError):
        execute_decide_command(
            route_id="private",
            questions_path=questions_path,
            state_file=None,
            state_json='{"x": 1}',
            lockfile_path=None,
            raw_mode=True,
            sensitivity=Sensitivity.LOCAL_ONLY,
            timeout_sec=5.0,
            telemetry_path=tmp_path / "telemetry" / "decisions.jsonl",
            transport=_FakeTransport(body="{}"),
        )
