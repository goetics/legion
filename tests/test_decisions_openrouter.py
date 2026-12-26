from __future__ import annotations

import http.client
import json
import os
import urllib.request
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Self

import pytest

from legion.decisions.openrouter import (
    OPENROUTER_DECISIONS_URL,
    OpenRouterDecisionClient,
    UrllibDecisionTransport,
)
from legion.decisions.types import (
    GEMINI_DECISION_2_MODEL_ID,
    GEMINI_DECISION_2_SNAPSHOT_ID,
    ChoiceQuestion,
    DecisionAuthError,
    DecisionSchemaError,
    DecisionTimeoutError,
    DecisionTransportError,
    NoulQuestion,
    ScoreQuestion,
    SensitivityError,
)
from legion.domain.models import Sensitivity

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "openrouter_gd2_batch_response.json"


class _FakeTransport:
    def __init__(
        self,
        *,
        status: int = 200,
        body: str = "{}",
        exc: Exception | None = None,
    ) -> None:
        self.status = status
        self.body = body
        self.exc = exc
        self.calls: list[dict[str, Any]] = []

    def post_json(
        self,
        url: str,
        *,
        headers: Mapping[str, str],
        payload: Mapping[str, object],
        timeout_sec: float,
    ) -> tuple[int, str]:
        self.calls.append(
            {
                "url": url,
                "headers": dict(headers),
                "payload": dict(payload),
                "timeout_sec": timeout_sec,
            }
        )
        if self.exc is not None:
            raise self.exc
        return self.status, self.body


def _fixture_questions() -> tuple[
    dict[str, NoulQuestion], dict[str, ChoiceQuestion], dict[str, ScoreQuestion]
]:
    nouls = {
        "is_green": NoulQuestion(
            instructions="Determine whether the test run succeeded.",
            true_criteria="exit_code is 0 and tests_failed is 0.",
            false_criteria="exit_code is non-zero or any test failed.",
        )
    }
    choices = {
        "next_action": ChoiceQuestion(
            instructions="Select the next workflow action based on the test result.",
            options={
                "merge": "All tests passed cleanly with exit_code 0.",
                "retry": "Tests failed and need a retry.",
                "other": "None of the above or insufficient information.",
            },
        )
    }
    scores = {
        "readiness": ScoreQuestion(
            instructions="Rate merge readiness from low to high.",
            levels=("not_ready", "needs_review", "ready"),
        )
    }
    return nouls, choices, scores


def test_openrouter_adapter_contract_against_verified_fixture(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    fixture = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    transport = _FakeTransport(status=200, body=json.dumps(fixture["response"]))
    monkeypatch.setenv("LEGION_OPENROUTER_API_KEY", "sk-or-test-secret-12345")
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)

    telemetry_path = tmp_path / "decisions.jsonl"
    client = OpenRouterDecisionClient(
        route_id="merge-gate",
        transport=transport,
        telemetry_path=telemetry_path,
    )

    nouls, choices, scores = _fixture_questions()
    state = {"exit_code": 0, "tests_passed": 12, "tests_failed": 0, "secret_note": "DO_NOT_LOG_STATE"}
    resp = client.evaluate(state=state, nouls=nouls, choices=choices, scores=scores, timeout_sec=7.5)

    # Verify wire request invariants.
    assert len(transport.calls) == 1
    sent = transport.calls[0]
    assert sent["url"] == OPENROUTER_DECISIONS_URL
    assert sent["timeout_sec"] == 7.5
    assert sent["headers"]["Authorization"] == "Bearer sk-or-test-secret-12345"
    assert sent["payload"]["model"] == GEMINI_DECISION_2_MODEL_ID
    assert sent["payload"]["provider"] == {"data_collection": "deny"}

    # Verify parsed response matches verified live fixture.
    assert resp.model_version_id == "google/gemini-decision-2-20261215"
    assert resp.input_tokens == 249
    assert resp.nouls["is_green"].probability == pytest.approx(0.9943470152135432)
    assert resp.nouls["is_green"].derived_confidence == pytest.approx(abs(2 * 0.9943470152135432 - 1.0))
    assert resp.nouls["is_green"].provider_confidence == pytest.approx(0.9943470152135432)
    assert resp.choices["next_action"].choice == "merge"
    assert resp.choices["next_action"].confidence == pytest.approx(0.9773016108897676)
    assert resp.scores["readiness"].expected_score == pytest.approx(1.605354386985101)
    assert len(resp.scores["readiness"].probabilities) == 3
    assert resp.scores["readiness"].probabilities[2] == pytest.approx(0.6231154325692019)

    # Verify bounded telemetry excludes secrets and raw state.
    raw_lines = telemetry_path.read_text(encoding="utf-8").splitlines()
    assert len(raw_lines) == 1
    assert "sk-or-test-secret-12345" not in raw_lines[0]
    assert "DO_NOT_LOG_STATE" not in raw_lines[0]
    record = json.loads(raw_lines[0])
    assert record["route_id"] == "merge-gate"
    assert record["model_version_id"] == "google/gemini-decision-2-20261215"
    assert record["input_tokens"] == 249
    assert record["outcome"] == "ok"
    assert record["error_code"] is None


def test_openrouter_adapter_hard_rejects_local_only_before_transport_or_key(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.delenv("LEGION_OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    transport = _FakeTransport()
    telemetry_path = tmp_path / "decisions.jsonl"
    client = OpenRouterDecisionClient(
        sensitivity=Sensitivity.LOCAL_ONLY,
        route_id="private-route",
        transport=transport,
        telemetry_path=telemetry_path,
    )
    nouls, _, _ = _fixture_questions()

    with pytest.raises(SensitivityError):
        client.evaluate(state="sensitive", nouls=nouls)

    assert transport.calls == []
    record = json.loads(telemetry_path.read_text(encoding="utf-8").splitlines()[0])
    assert record["outcome"] == "error"
    assert record["error_code"] == "SENSITIVITY_VIOLATION"


def test_openrouter_adapter_falls_back_to_openrouter_api_key_env(monkeypatch: pytest.MonkeyPatch) -> None:
    fixture = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    transport = _FakeTransport(status=200, body=json.dumps(fixture["response"]))
    monkeypatch.delenv("LEGION_OPENROUTER_API_KEY", raising=False)
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-fallback-key")

    client = OpenRouterDecisionClient(transport=transport)
    nouls, choices, scores = _fixture_questions()
    client.evaluate(state="ok", nouls=nouls, choices=choices, scores=scores)
    assert transport.calls[0]["headers"]["Authorization"] == "Bearer sk-or-fallback-key"


def test_openrouter_adapter_raises_typed_errors_with_zero_silent_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    nouls, choices, scores = _fixture_questions()

    # Missing key -> DecisionAuthError
    monkeypatch.delenv("LEGION_OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    client_no_key = OpenRouterDecisionClient(transport=_FakeTransport())
    with pytest.raises(DecisionAuthError):
        client_no_key.evaluate(state="ok", nouls=nouls)

    # HTTP 401 -> DecisionAuthError
    client_401 = OpenRouterDecisionClient(api_key="k", transport=_FakeTransport(status=401, body="unauth"))
    with pytest.raises(DecisionAuthError):
        client_401.evaluate(state="ok", nouls=nouls)

    # HTTP 503 -> DecisionTransportError
    client_503 = OpenRouterDecisionClient(api_key="k", transport=_FakeTransport(status=503, body="down"))
    with pytest.raises(DecisionTransportError):
        client_503.evaluate(state="ok", nouls=nouls)

    # Timeout -> DecisionTimeoutError
    client_timeout = OpenRouterDecisionClient(
        api_key="k",
        transport=_FakeTransport(exc=DecisionTimeoutError("timed out")),
    )
    with pytest.raises(DecisionTimeoutError):
        client_timeout.evaluate(state="ok", nouls=nouls)

    # Malformed JSON / missing answer -> DecisionSchemaError
    client_bad_json = OpenRouterDecisionClient(api_key="k", transport=_FakeTransport(status=200, body="{bad"))
    with pytest.raises(DecisionSchemaError):
        client_bad_json.evaluate(state="ok", nouls=nouls)

    partial = json.dumps(
        {"model": GEMINI_DECISION_2_SNAPSHOT_ID, "answers": {}, "usage": {"input_tokens": 1}}
    )
    client_missing = OpenRouterDecisionClient(api_key="k", transport=_FakeTransport(status=200, body=partial))
    with pytest.raises(DecisionSchemaError):
        client_missing.evaluate(state="ok", nouls=nouls, choices=choices, scores=scores)


def test_openrouter_rejects_missing_or_drifted_model_and_contradictory_answers() -> None:
    fixture = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    nouls, choices, scores = _fixture_questions()

    # Missing model field must fail closed (never silently substitute alias).
    no_model = json.loads(json.dumps(fixture["response"]))
    del no_model["model"]
    with pytest.raises(DecisionSchemaError):
        OpenRouterDecisionClient(
            api_key="k",
            transport=_FakeTransport(status=200, body=json.dumps(no_model)),
        ).evaluate(state="ok", nouls=nouls, choices=choices, scores=scores)

    # Drifted snapshot model must fail closed.
    drifted = json.loads(json.dumps(fixture["response"]))
    drifted["model"] = "google/gemini-decision-2-20990101"
    with pytest.raises(DecisionSchemaError):
        OpenRouterDecisionClient(
            api_key="k",
            transport=_FakeTransport(status=200, body=json.dumps(drifted)),
        ).evaluate(state="ok", nouls=nouls, choices=choices, scores=scores)

    # Contradictory choice distribution (missing keys / choice != argmax / confidence mismatch).
    bad_choice = json.loads(json.dumps(fixture["response"]))
    bad_choice["answers"]["next_action"]["probabilities"] = {"other": 1.0}
    with pytest.raises(DecisionSchemaError):
        OpenRouterDecisionClient(
            api_key="k",
            transport=_FakeTransport(status=200, body=json.dumps(bad_choice)),
        ).evaluate(state="ok", nouls=nouls, choices=choices, scores=scores)

    # Out-of-bounds score (999 on 3 levels) must fail closed.
    bad_score = json.loads(json.dumps(fixture["response"]))
    bad_score["answers"]["readiness"]["score"] = 999.0
    with pytest.raises(DecisionSchemaError):
        OpenRouterDecisionClient(
            api_key="k",
            transport=_FakeTransport(status=200, body=json.dumps(bad_score)),
        ).evaluate(state="ok", nouls=nouls, choices=choices, scores=scores)


def test_sensitivity_error_preserved_when_error_telemetry_fails(tmp_path: Path) -> None:
    nouls, _, _ = _fixture_questions()
    # Oversized route_id triggers serialize_bounded_record InvalidInputError inside error telemetry.
    client = OpenRouterDecisionClient(
        sensitivity=Sensitivity.LOCAL_ONLY,
        route_id="r" * 5000,
        transport=_FakeTransport(),
        telemetry_path=tmp_path / "decisions.jsonl",
    )
    with pytest.raises(SensitivityError):
        client.evaluate(state="secret", nouls=nouls)


def test_urllib_transport_wraps_incomplete_read_into_transport_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _BrokenResp:
        status = 200

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def read(self) -> bytes:
            raise http.client.IncompleteRead(b'{"partial":')

    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=10.0: _BrokenResp())
    transport = UrllibDecisionTransport()
    with pytest.raises(DecisionTransportError):
        transport.post_json(
            OPENROUTER_DECISIONS_URL,
            headers={"Authorization": "Bearer k"},
            payload={"model": GEMINI_DECISION_2_MODEL_ID},
            timeout_sec=5.0,
        )


@pytest.mark.skipif(
    os.environ.get("LEGION_RUN_LIVE_DECISION_TESTS") != "1",
    reason="Opt-in live OpenRouter smoke test (set LEGION_RUN_LIVE_DECISION_TESTS=1)",
)
def test_openrouter_live_smoke_opt_in() -> None:
    client = OpenRouterDecisionClient(route_id="live-smoke")
    nouls, choices, scores = _fixture_questions()
    resp = client.evaluate(
        state={"exit_code": 0, "tests_passed": 1, "tests_failed": 0},
        nouls=nouls,
        choices=choices,
        scores=scores,
    )
    assert resp.input_tokens > 0
    assert 0.0 <= resp.nouls["is_green"].probability <= 1.0
