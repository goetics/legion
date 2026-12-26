import json
import os
from pathlib import Path

import pytest

from legion.decisions import (
    GEMINI_DECISION_2_SNAPSHOT_ID,
    OPENROUTER_DECISIONS_URL,
    CalibrationLockfile,
    CalibrationLockfileError,
    DecisionAuthError,
    DecisionSchemaError,
    DecisionTimeoutError,
    DecisionTransportError,
    DecisionValidationError,
    FailoverDecisionClient,
    GoogleDirectDecisionClient,
    ScoreQuestion,
    SensitivityError,
    compute_questions_hash,
    verify_lockfile,
    write_lockfile,
)
from legion.decisions.cli_helpers import execute_decide_command
from legion.domain.models import Sensitivity

DIRECT = "https://generativelanguage.googleapis.com/v1beta/decisions"
SCORES = {"rank": ScoreQuestion(instructions="private instruction", levels=("low", "high"))}
STATE = {"data": "private state"}
ANSWER = {"type": "score", "score": 0.75, "confidence": 0.75, "probabilities": {"0": 0.25, "1": 0.75}}
ROUTER = {
    "model": GEMINI_DECISION_2_SNAPSHOT_ID,
    "usage": {"input_tokens": 14},
    "answers": {"rank": ANSWER},
}
GOOGLE_LIVE = {
    "usage": {"total_tokens": 14, "total_input_tokens": 14, "total_output_tokens": 0},
    "answers": {"rank": ANSWER},
}
GOOGLE = {
    "model": "gemini-decision-2-20261215",
    "usageMetadata": {"promptTokenCount": 14},
    "answers": {"rank": {**ANSWER, "probabilities": [0.25, 0.75]}},
}


class Transport:
    def __init__(self, *results):
        self.results = iter(results)
        self.calls = []

    def post_json(self, url, *, headers, payload, timeout_sec):
        self.calls.append((url, headers, payload))
        response = next(self.results)
        if isinstance(response, Exception):
            raise response
        return response


@pytest.fixture(autouse=True)
def configure(monkeypatch, tmp_path):
    monkeypatch.delenv("GEMINI_API_ROUTING_MODE", raising=False)
    monkeypatch.delenv("LEGION_CONFIG", raising=False)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    monkeypatch.setenv("GEMINI_API_KEY", "google-secret")
    monkeypatch.setenv("GOOGLE_API_KEY", "secondary-secret")
    monkeypatch.setenv("LEGION_OPENROUTER_API_KEY", "router-secret")


@pytest.mark.parametrize("client_type", [GoogleDirectDecisionClient, FailoverDecisionClient])
@pytest.mark.parametrize("response", [GOOGLE_LIVE, GOOGLE, {**ROUTER, "model": GOOGLE["model"]}])
def test_direct_and_calibration_parity(client_type, response, tmp_path: Path):
    transport = Transport((200, json.dumps(response)))
    path = tmp_path / "decision.jsonl"
    client = client_type(transport=transport, telemetry_path=path, route_id="review")
    result = client.evaluate(state=STATE, scores=SCORES)
    [(url, headers, payload)] = transport.calls
    assert url == DIRECT
    assert headers["x-goog-api-key"] == "google-secret"
    assert payload == {
        "model": "gemini-decision-2",
        "input": '{"data":"private state"}',
        "questions": {
            "rank": {"type": "score", "instructions": "private instruction", "criteria": ["low", "high"]}
        },
    }
    assert result.provider_surface == "google_direct"
    assert result.failover_reason is None
    assert result.input_tokens == 14
    assert result.scores["rank"].probabilities == (0.25, 0.75)
    assert client.capabilities.model_version_id == result.model_version_id == GEMINI_DECISION_2_SNAPSHOT_ID
    lock = CalibrationLockfile(
        "review", compute_questions_hash(scores=SCORES), GEMINI_DECISION_2_SNAPSHOT_ID, 0.01, 100
    )
    verify_lockfile(
        lock,
        route_id="review",
        question_prompt_hash=compute_questions_hash(scores=SCORES),
        model_version_id=result.model_version_id,
    )
    record = json.loads(path.read_text())
    assert record["route_id"] == "review"
    assert record["provider_surface"] == "google_direct"
    assert record["model_version_id"] == GEMINI_DECISION_2_SNAPSHOT_ID
    assert record["failover_reason"] is None
    assert "secret" not in path.read_text()
    assert "private" not in path.read_text()


@pytest.mark.parametrize(
    ("error", "reason"),
    [
        ((402, ""), "google_http_402"),
        ((429, ""), "google_rate_limited"),
        ((429, '{"error":{"status":"RESOURCE_EXHAUSTED"}}'), "google_resource_exhausted"),
        ((404, ""), "google_model_not_offered"),
        ((503, "private response"), "google_http_503"),
        (DecisionTimeoutError("timeout"), "google_timeout"),
        (ConnectionError(), "google_transport_error"),
        (None, "missing_google_api_key"),
    ],
)
def test_fallback(error, reason, tmp_path: Path, monkeypatch):
    results = [(200, json.dumps(ROUTER))]
    if error is None:
        monkeypatch.delenv("GEMINI_API_KEY")
        monkeypatch.delenv("GOOGLE_API_KEY")
    else:
        results.insert(0, error)
    transport = Transport(*results)
    path = tmp_path / "decision.jsonl"
    result = FailoverDecisionClient(transport=transport, telemetry_path=path).evaluate(
        state=STATE, scores=SCORES
    )
    assert result.provider_surface == "openrouter_fallback"
    assert result.failover_reason == reason
    assert result.model_version_id == GEMINI_DECISION_2_SNAPSHOT_ID
    assert [call[0] for call in transport.calls] == (
        [DIRECT, OPENROUTER_DECISIONS_URL] if error else [OPENROUTER_DECISIONS_URL]
    )
    _, headers, payload = transport.calls[-1]
    assert headers["Authorization"] == "Bearer router-secret"
    assert payload["model"] == "google/gemini-decision-2"
    assert payload["provider"] == {"data_collection": "deny"}
    record = json.loads(path.read_text())
    assert record["provider_surface"] == "openrouter_fallback"
    assert record["model_version_id"] == GEMINI_DECISION_2_SNAPSHOT_ID
    assert record["failover_reason"] == reason
    assert record["outcome"] == "ok"
    assert "secret" not in path.read_text()
    assert "private" not in path.read_text()


@pytest.mark.parametrize(
    ("status", "error"),
    [
        (400, DecisionTransportError),
        (401, DecisionAuthError),
        (403, DecisionAuthError),
        (422, DecisionTransportError),
    ],
)
def test_http_errors_stop(status, error):
    transport = Transport((status, '{"error":{"status":"INVALID_ARGUMENT"}}'))
    with pytest.raises(error) as exc:
        FailoverDecisionClient(transport=transport).evaluate(state=STATE, scores=SCORES)
    assert len(transport.calls) == 1
    if isinstance(exc.value, DecisionTransportError):
        assert exc.value.status_code == status
        assert exc.value.error_status == "INVALID_ARGUMENT"


@pytest.mark.parametrize(
    "response",
    [
        {**GOOGLE, "model": None},
        {**GOOGLE, "model": "gemini-decision-2-20261216"},
        {**GOOGLE, "modelVersion": "gemini-decision-2-20261216"},
        {**GOOGLE, "usageMetadata": {"promptTokenCount": True}},
        {**GOOGLE, "answers": {"rank": {**ANSWER, "probabilities": [1.0]}}},
        {**GOOGLE, "answers": {"rank": {**ANSWER, "probabilities": [0.5, 0.5]}}},
        {},
    ],
)
def test_invalid_response_stops(response):
    transport = Transport((200, json.dumps(response)))
    with pytest.raises(DecisionSchemaError):
        FailoverDecisionClient(transport=transport).evaluate(state=STATE, scores=SCORES)
    assert len(transport.calls) == 1


def test_validation_stops():
    transport = Transport()
    with pytest.raises(DecisionValidationError):
        FailoverDecisionClient(transport=transport).evaluate(state=STATE)
    assert not transport.calls


def test_failed_fallback_is_logged_once(tmp_path: Path):
    transport = Transport((503, "private response"), (403, "private response"))
    path = tmp_path / "decision.jsonl"
    with pytest.raises(DecisionAuthError):
        FailoverDecisionClient(transport=transport, telemetry_path=path).evaluate(state=STATE, scores=SCORES)
    assert len(transport.calls) == 2
    record = json.loads(path.read_text())
    assert record["outcome"] == "error"
    assert record["error_code"] == "DECISION_AUTH_ERROR"
    assert record["failover_reason"] == "google_http_503"
    assert record["provider_surface"] == "openrouter_fallback"
    assert "private" not in path.read_text()
    assert "secret" not in path.read_text()


def test_modes(monkeypatch):
    transport = Transport((503, ""), (200, json.dumps(ROUTER)), (200, json.dumps(GOOGLE)))
    client = FailoverDecisionClient(transport=transport)
    monkeypatch.setenv("GEMINI_API_ROUTING_MODE", "direct_only")
    with pytest.raises(DecisionTransportError):
        client.evaluate(state=STATE, scores=SCORES)
    monkeypatch.setenv("GEMINI_API_ROUTING_MODE", "openrouter_only")
    assert client.evaluate(state=STATE, scores=SCORES).failover_reason is None
    monkeypatch.setenv("GEMINI_API_ROUTING_MODE", "direct_first")
    monkeypatch.delenv("GEMINI_API_KEY")
    assert client.evaluate(state=STATE, scores=SCORES).provider_surface == "google_direct"
    assert [call[0] for call in transport.calls] == [DIRECT, OPENROUTER_DECISIONS_URL, DIRECT]
    assert transport.calls[-1][1]["x-goog-api-key"] == "secondary-secret"


@pytest.mark.parametrize("client_type", [GoogleDirectDecisionClient, FailoverDecisionClient])
def test_local_only_before_keys(client_type, monkeypatch):
    class NoKeys(dict):
        def get(self, key, default=None):
            assert not key.endswith("_API_KEY")
            return super().get(key, default)

    transport = Transport()
    monkeypatch.setattr(os, "environ", NoKeys(os.environ))
    client = client_type(transport=transport, sensitivity="local_only")
    with pytest.raises(SensitivityError):
        client.evaluate(state=STATE, scores=SCORES)
    with pytest.raises(SensitivityError):
        client.evaluate(state=STATE, scores=SCORES, sensitivity=Sensitivity.NONSENSITIVE)
    with pytest.raises(SensitivityError):
        client_type(transport=transport).evaluate(state=STATE, scores=SCORES, sensitivity="local_only")
    assert not transport.calls


def test_cli_calibration_and_surface(tmp_path: Path):
    questions = tmp_path / "questions.json"
    questions.write_text(
        json.dumps({"scores": {"rank": {"instructions": "private instruction", "levels": ["low", "high"]}}})
    )
    lock_path = tmp_path / "lock.json"
    transport = Transport((200, json.dumps(GOOGLE)))
    args = {
        "route_id": "review",
        "questions_path": questions,
        "state_file": None,
        "state_json": json.dumps(STATE),
        "lockfile_path": lock_path,
        "raw_mode": False,
        "sensitivity": Sensitivity.NONSENSITIVE,
        "timeout_sec": 5.0,
        "telemetry_path": tmp_path / "decisions.jsonl",
        "transport": transport,
    }
    q_hash = compute_questions_hash(scores=SCORES)
    for route, prompt_hash, snapshot in [
        ("other", q_hash, GEMINI_DECISION_2_SNAPSHOT_ID),
        ("review", "0" * 64, GEMINI_DECISION_2_SNAPSHOT_ID),
        ("review", q_hash, "google/gemini-decision-2-20261216"),
    ]:
        write_lockfile(
            CalibrationLockfile(route, prompt_hash, snapshot, 0.01, 100, score_tau_confidence=0.5), lock_path
        )
        with pytest.raises(CalibrationLockfileError):
            execute_decide_command(**args)
    assert not transport.calls
    write_lockfile(
        CalibrationLockfile(
            "review", q_hash, GEMINI_DECISION_2_SNAPSHOT_ID, 0.01, 100, score_tau_confidence=0.5
        ),
        lock_path,
    )
    result = execute_decide_command(**args)
    assert result["provider_surface"] == "google_direct"
    assert result["failover_reason"] is None
    assert result["gates"]["scores"]["rank"]["outcome"] == "ACCEPT"
