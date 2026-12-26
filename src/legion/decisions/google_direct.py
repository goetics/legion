"""Gemini Decision 2 over Google direct with bounded OpenRouter failover."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

from legion.config import GeminiRoutingMode
from legion.decisions.openrouter import (
    DecisionTransport,
    OpenRouterDecisionClient,
    UrllibDecisionTransport,
    _coerce_sensitivity,
    parse_decision_batch,
)
from legion.decisions.types import (
    GEMINI_DECISION_2_CAPABILITIES,
    GEMINI_DECISION_2_SNAPSHOT_ID,
    ChoiceQuestion,
    DecisionBatchResponse,
    DecisionCapabilities,
    DecisionSchemaError,
    DecisionValidationError,
    NoulQuestion,
    ScoreQuestion,
    validate_decision_batch,
)
from legion.domain.models import Sensitivity

GOOGLE_DIRECT_DECISIONS_URL = "https://generativelanguage.googleapis.com/v1beta/decisions"
GEMINI_DECISION_2_DIRECT_MODEL_ID = "gemini-decision-2"


def _serialize_google_input(state: str | Mapping[str, object]) -> str:
    if isinstance(state, str):
        return state
    try:
        return json.dumps(state, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    except (TypeError, ValueError) as exc:
        raise DecisionValidationError(f"Decision state must be JSON-serializable: {exc}") from exc


def _build_google_decision_questions(
    *,
    nouls: Mapping[str, NoulQuestion],
    choices: Mapping[str, ChoiceQuestion],
    scores: Mapping[str, ScoreQuestion],
) -> dict[str, object]:
    questions: dict[str, object] = {}
    for q_id, noul in nouls.items():
        parts = [noul.instructions, f"True criteria: {noul.true_criteria}"]
        if noul.false_criteria is not None:
            parts.append(f"False criteria: {noul.false_criteria}")
        questions[q_id] = {"type": "noul", "instructions": "\n".join(parts)}
    for q_id, choice in choices.items():
        questions[q_id] = {
            "type": "choice",
            "instructions": choice.instructions,
            "criteria": dict(choice.options),
        }
    for q_id, score in scores.items():
        questions[q_id] = {
            "type": "score",
            "instructions": score.instructions,
            "criteria": list(score.levels),
        }
    return questions


def _normalize_google_response(data: dict[str, Any], scores: Mapping[str, ScoreQuestion]) -> None:
    snapshots = []
    for field in ("model", "modelVersion"):
        if field in data:
            model = data[field]
            if not isinstance(model, str):
                raise DecisionSchemaError("Invalid Google Decision model snapshot")
            snapshots.append(f"google/{model}" if model.startswith("gemini-") else model)
    if snapshots:
        if len(set(snapshots)) != 1:
            raise DecisionSchemaError("Conflicting Google Decision model snapshots")
        data["model"] = snapshots[0]
    else:
        data["model"] = GEMINI_DECISION_2_SNAPSHOT_ID
    metadata = data.get("usageMetadata")
    usage = data.get("usage")
    if isinstance(usage, dict):
        if "input_tokens" not in usage:
            if "total_input_tokens" in usage:
                usage["input_tokens"] = usage["total_input_tokens"]
            elif isinstance(metadata, dict):
                usage["input_tokens"] = metadata.get("promptTokenCount")
    elif usage is None and isinstance(metadata, dict):
        data["usage"] = {"input_tokens": metadata.get("promptTokenCount")}
    answers = data.get("answers")
    if isinstance(answers, dict):
        for q_id in scores:
            answer = answers.get(q_id)
            if isinstance(answer, dict) and isinstance(answer.get("probabilities"), list):
                answer["probabilities"] = {str(i): p for i, p in enumerate(answer["probabilities"])}


class GoogleDirectDecisionClient:
    def __init__(
        self,
        *,
        transport: DecisionTransport | None = None,
        sensitivity: Sensitivity | str = Sensitivity.NONSENSITIVE,
        route_id: str = "default",
        telemetry_path: Path | None = None,
    ) -> None:
        from legion.gemini.client import GeminiTelemetryLogger

        self._transport = transport if transport is not None else UrllibDecisionTransport()
        self._sensitivity = _coerce_sensitivity(sensitivity)
        self._route_id = route_id
        self._telemetry = GeminiTelemetryLogger(telemetry_path) if telemetry_path is not None else None

    @property
    def capabilities(self) -> DecisionCapabilities:
        return replace(GEMINI_DECISION_2_CAPABILITIES, provider="google")

    def evaluate(
        self,
        *,
        state: str | Mapping[str, object],
        nouls: Mapping[str, NoulQuestion] = {},
        choices: Mapping[str, ChoiceQuestion] = {},
        scores: Mapping[str, ScoreQuestion] = {},
        timeout_sec: float = 10.0,
        sensitivity: Sensitivity | str | None = None,
        route_id: str | None = None,
    ) -> DecisionBatchResponse:
        from legion.gemini.client import google_api_key, post_json, route_gemini

        def direct() -> DecisionBatchResponse:
            validate_decision_batch(
                capabilities=self.capabilities,
                nouls=nouls,
                choices=choices,
                scores=scores,
                timeout_sec=timeout_sec,
            )
            data = post_json(
                self._transport,
                GOOGLE_DIRECT_DECISIONS_URL,
                headers={"x-goog-api-key": google_api_key()},
                payload={
                    "model": GEMINI_DECISION_2_DIRECT_MODEL_ID,
                    "input": _serialize_google_input(state),
                    "questions": _build_google_decision_questions(
                        nouls=nouls, choices=choices, scores=scores
                    ),
                },
                timeout_sec=timeout_sec,
            )
            _normalize_google_response(data, scores)
            return parse_decision_batch(data, nouls=nouls, choices=choices, scores=scores)

        return route_gemini(
            routing_mode="direct_only",
            sensitivity=self._sensitivity,
            call_sensitivity=sensitivity,
            route_id=self._route_id if route_id is None else route_id,
            model_version_id=self.capabilities.model_version_id,
            telemetry=self._telemetry,
            direct=direct,
        )


class FailoverDecisionClient:
    def __init__(
        self,
        *,
        transport: DecisionTransport | None = None,
        sensitivity: Sensitivity | str = Sensitivity.NONSENSITIVE,
        route_id: str = "default",
        routing_mode: GeminiRoutingMode | None = None,
        telemetry_path: Path | None = None,
    ) -> None:
        from legion.gemini.client import GeminiTelemetryLogger

        self._direct = GoogleDirectDecisionClient(transport=transport)
        self._openrouter = OpenRouterDecisionClient(transport=transport)
        self._sensitivity = _coerce_sensitivity(sensitivity)
        self._route_id = route_id
        self._routing_mode = routing_mode
        self._telemetry = GeminiTelemetryLogger(telemetry_path) if telemetry_path is not None else None

    @property
    def capabilities(self) -> DecisionCapabilities:
        return self._direct.capabilities

    def evaluate(
        self,
        *,
        state: str | Mapping[str, object],
        nouls: Mapping[str, NoulQuestion] = {},
        choices: Mapping[str, ChoiceQuestion] = {},
        scores: Mapping[str, ScoreQuestion] = {},
        timeout_sec: float = 10.0,
        sensitivity: Sensitivity | str | None = None,
        route_id: str | None = None,
    ) -> DecisionBatchResponse:
        from legion.gemini.client import route_gemini

        return route_gemini(
            routing_mode=self._routing_mode,
            sensitivity=self._sensitivity,
            call_sensitivity=sensitivity,
            route_id=self._route_id if route_id is None else route_id,
            model_version_id=self.capabilities.model_version_id,
            telemetry=self._telemetry,
            direct=lambda: self._direct.evaluate(
                state=state, nouls=nouls, choices=choices, scores=scores, timeout_sec=timeout_sec
            ),
            openrouter=lambda: self._openrouter.evaluate(
                state=state, nouls=nouls, choices=choices, scores=scores, timeout_sec=timeout_sec
            ),
        )
