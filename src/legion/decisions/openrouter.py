"""OpenRouter Gemini Decision 2 adapter with sensitivity boundary and bounded JSONL telemetry."""

from __future__ import annotations

import contextlib
import http.client
import json
import math
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from legion.config import load_secret_env
from legion.decisions.types import (
    GEMINI_DECISION_2_CAPABILITIES,
    GEMINI_DECISION_2_MODEL_ID,
    GEMINI_DECISION_2_SNAPSHOT_ID,
    ChoiceQuestion,
    ChoiceResult,
    DecisionAuthError,
    DecisionBatchResponse,
    DecisionCapabilities,
    DecisionError,
    DecisionSchemaError,
    DecisionTimeoutError,
    DecisionTransportError,
    DecisionValidationError,
    NoulQuestion,
    NoulResult,
    ScoreQuestion,
    ScoreResult,
    SensitivityError,
    validate_decision_batch,
)
from legion.domain.errors import LegionError, StorageError
from legion.domain.models import Sensitivity
from legion.telemetry.logger import MAX_RECORD_BYTES, serialize_bounded_record

OPENROUTER_DECISIONS_URL = "https://openrouter.ai/api/v1/decisions"


class DecisionTransport(Protocol):
    """Injectable HTTP transport protocol for deterministic offline testing."""

    def post_json(
        self,
        url: str,
        *,
        headers: Mapping[str, str],
        payload: Mapping[str, object],
        timeout_sec: float,
    ) -> tuple[int, str]: ...


class UrllibDecisionTransport:
    """Stdlib urllib.request HTTPS transport shared by the Gemini endpoints."""

    def post_json(
        self,
        url: str,
        *,
        headers: Mapping[str, str],
        payload: Mapping[str, object],
        timeout_sec: float,
    ) -> tuple[int, str]:
        parsed = urllib.parse.urlparse(url)
        if parsed.scheme != "https":
            raise DecisionValidationError(f"Endpoint must use https://, got {parsed.scheme!r}")

        data = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(url, data=data, headers=dict(headers), method="POST")  # noqa: S310
        try:
            with urllib.request.urlopen(request, timeout=timeout_sec) as resp:  # noqa: S310
                body = resp.read().decode("utf-8", errors="replace")
                return int(resp.status), body
        except urllib.error.HTTPError as exc:
            try:
                body = exc.read().decode("utf-8", errors="replace")
            except TimeoutError as read_exc:
                raise DecisionTimeoutError(
                    f"Error body read timed out after {timeout_sec}s", status_code=exc.code
                ) from read_exc
            except (http.client.HTTPException, OSError) as read_exc:
                raise DecisionTransportError("Error body read failed", status_code=exc.code) from read_exc
            return int(exc.code), body
        except TimeoutError as exc:
            raise DecisionTimeoutError(f"Request timed out after {timeout_sec}s") from exc
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, TimeoutError):
                raise DecisionTimeoutError(f"Request timed out after {timeout_sec}s") from exc
            raise DecisionTransportError("HTTP transport failure") from exc
        except (http.client.HTTPException, OSError) as exc:
            raise DecisionTransportError("HTTP transport failure") from exc


@dataclass(frozen=True)
class DecisionTelemetryEvent:
    timestamp_utc: str
    route_id: str
    model_version_id: str
    input_tokens: int
    latency_ms: float
    outcome: str
    error_code: str | None = None
    provider_surface: str | None = None
    failover_reason: str | None = None

    def to_record(self) -> dict[str, Any]:
        return {
            "timestamp_utc": self.timestamp_utc,
            "route_id": self.route_id,
            "model_version_id": self.model_version_id,
            "input_tokens": self.input_tokens,
            "latency_ms": self.latency_ms,
            "outcome": self.outcome,
            "error_code": self.error_code,
            "provider_surface": self.provider_surface,
            "failover_reason": self.failover_reason,
        }


class DecisionTelemetryLogger:
    """Lock-free single-write O_APPEND JSONL telemetry writer for decision calls."""

    def __init__(self, path: Path, *, max_record_bytes: int = MAX_RECORD_BYTES) -> None:
        self._path = path
        self._max_record_bytes = max_record_bytes

    @property
    def path(self) -> Path:
        return self._path

    def append(self, event: DecisionTelemetryEvent) -> Path:
        payload = serialize_bounded_record(event.to_record(), max_bytes=self._max_record_bytes)
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(self._path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
        except OSError as exc:
            raise StorageError(f"Failed opening decision telemetry log {self._path}: {exc}") from exc

        try:
            written = os.write(fd, payload)
        except OSError as exc:
            raise StorageError(f"Failed appending decision telemetry log {self._path}: {exc}") from exc
        finally:
            with contextlib.suppress(OSError):
                os.close(fd)

        if written != len(payload):
            raise StorageError(
                f"Short write appending decision telemetry log {self._path}: "
                f"wrote {written} of {len(payload)} bytes"
            )
        return self._path


def _parse_unit_float(value: object, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise DecisionSchemaError(f"{field_name} must be a number, got {type(value).__name__}")
    result = float(value)
    if not math.isfinite(result) or not (0.0 <= result <= 1.0):
        raise DecisionSchemaError(f"{field_name} must be finite in [0.0, 1.0], got {result!r}")
    return result


def _parse_finite_float(value: object, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise DecisionSchemaError(f"{field_name} must be a number, got {type(value).__name__}")
    result = float(value)
    if not math.isfinite(result):
        raise DecisionSchemaError(f"{field_name} must be finite, got {result!r}")
    return result


def _coerce_sensitivity(value: Sensitivity | str) -> Sensitivity:
    if isinstance(value, Sensitivity):
        return value
    try:
        return Sensitivity(value)
    except ValueError as exc:
        raise DecisionValidationError(f"Unknown sensitivity tier: {value!r}") from exc


def build_decision_questions(
    *,
    nouls: Mapping[str, NoulQuestion],
    choices: Mapping[str, ChoiceQuestion],
    scores: Mapping[str, ScoreQuestion],
) -> dict[str, object]:
    """Serialize the question types common to both Decision 2 endpoints."""
    questions: dict[str, object] = {}

    for q_id, noul in nouls.items():
        entry: dict[str, object] = {
            "type": "noul",
            "instructions": noul.instructions,
            "true_criteria": noul.true_criteria,
        }
        if noul.false_criteria is not None:
            entry["false_criteria"] = noul.false_criteria
        questions[q_id] = entry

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


def build_openrouter_request_payload(
    *,
    state: str | Mapping[str, object],
    nouls: Mapping[str, NoulQuestion],
    choices: Mapping[str, ChoiceQuestion],
    scores: Mapping[str, ScoreQuestion],
) -> dict[str, object]:
    return {
        "model": GEMINI_DECISION_2_MODEL_ID,
        "provider": {"data_collection": "deny"},
        "state": state,
        "questions": build_decision_questions(nouls=nouls, choices=choices, scores=scores),
    }


def parse_openrouter_response(
    raw_body: str,
    *,
    nouls: Mapping[str, NoulQuestion],
    choices: Mapping[str, ChoiceQuestion],
    scores: Mapping[str, ScoreQuestion],
    expected_model_version_id: str | None = GEMINI_DECISION_2_SNAPSHOT_ID,
) -> DecisionBatchResponse:
    """Strictly parse OpenRouter /api/v1/decisions JSON into a typed DecisionBatchResponse."""
    try:
        parsed = json.loads(raw_body)
    except json.JSONDecodeError as exc:
        raise DecisionSchemaError(f"OpenRouter response is not valid JSON: {exc}") from exc

    if not isinstance(parsed, dict):
        raise DecisionSchemaError("OpenRouter response root must be a JSON object")

    return parse_decision_batch(
        parsed,
        nouls=nouls,
        choices=choices,
        scores=scores,
        expected_model_version_id=expected_model_version_id,
    )


def parse_decision_batch(
    parsed: dict[str, Any],
    *,
    nouls: Mapping[str, NoulQuestion],
    choices: Mapping[str, ChoiceQuestion],
    scores: Mapping[str, ScoreQuestion],
    expected_model_version_id: str | None = GEMINI_DECISION_2_SNAPSHOT_ID,
) -> DecisionBatchResponse:
    model_raw = parsed.get("model")
    if not isinstance(model_raw, str) or not model_raw.strip():
        raise DecisionSchemaError("Decision response missing non-empty 'model' snapshot identifier")
    model_version_id = model_raw.strip()
    if expected_model_version_id is not None and model_version_id != expected_model_version_id:
        raise DecisionSchemaError(
            f"Decision response model snapshot mismatch: expected {expected_model_version_id!r}, "
            f"got {model_version_id!r}"
        )

    answers = parsed.get("answers")
    if not isinstance(answers, dict):
        raise DecisionSchemaError("Decision response missing 'answers' object")

    usage = parsed.get("usage")
    if not isinstance(usage, dict):
        raise DecisionSchemaError("Decision response missing 'usage' object")
    input_tokens_raw = usage.get("input_tokens")
    if isinstance(input_tokens_raw, bool) or not isinstance(input_tokens_raw, int) or input_tokens_raw < 0:
        raise DecisionSchemaError("Decision response usage.input_tokens must be a non-negative integer")

    noul_results: dict[str, NoulResult] = {}
    for q_id in nouls:
        ans = answers.get(q_id)
        if not isinstance(ans, dict) or ans.get("type") != "noul":
            raise DecisionSchemaError(f"Missing or malformed noul answer for {q_id!r}")
        prob = _parse_unit_float(ans.get("noul"), f"answers.{q_id}.noul")
        conf_raw = ans.get("confidence")
        provider_conf = (
            None if conf_raw is None else _parse_unit_float(conf_raw, f"answers.{q_id}.confidence")
        )
        noul_results[q_id] = NoulResult(
            probability=prob,
            derived_confidence=abs(2.0 * prob - 1.0),
            provider_confidence=provider_conf,
        )

    choice_results: dict[str, ChoiceResult] = {}
    for q_id, choice_q in choices.items():
        ans = answers.get(q_id)
        if not isinstance(ans, dict) or ans.get("type") != "choice":
            raise DecisionSchemaError(f"Missing or malformed choice answer for {q_id!r}")
        selected = ans.get("choice")
        if not isinstance(selected, str) or selected not in choice_q.options:
            raise DecisionSchemaError(f"Choice answer {q_id!r} selected unknown option {selected!r}")
        probs_raw = ans.get("probabilities")
        if not isinstance(probs_raw, dict):
            raise DecisionSchemaError(f"Choice answer {q_id!r} missing 'probabilities' object")
        probs: dict[str, float] = {}
        for opt_key, opt_prob in probs_raw.items():
            if not isinstance(opt_key, str):
                raise DecisionSchemaError(f"Choice answer {q_id!r} has non-string probability key")
            probs[opt_key] = _parse_unit_float(opt_prob, f"answers.{q_id}.probabilities.{opt_key}")
        expected_opt_keys = set(choice_q.options.keys())
        if set(probs.keys()) != expected_opt_keys:
            raise DecisionSchemaError(
                f"Choice answer {q_id!r} probabilities keys {sorted(probs.keys())!r} do not match "
                f"declared options {sorted(expected_opt_keys)!r}"
            )
        prob_sum = sum(probs.values())
        if abs(prob_sum - 1.0) > 1e-2:
            raise DecisionSchemaError(
                f"Choice answer {q_id!r} probabilities do not sum to 1.0 (sum={prob_sum:.6f})"
            )
        max_prob = max(probs.values())
        if probs[selected] + 1e-6 < max_prob:
            raise DecisionSchemaError(
                f"Choice answer {q_id!r} selected {selected!r} (p={probs[selected]:.6f}) "
                f"below winning probability {max_prob:.6f}"
            )
        conf = _parse_unit_float(ans.get("confidence"), f"answers.{q_id}.confidence")
        if abs(conf - probs[selected]) > 1e-2:
            raise DecisionSchemaError(
                f"Choice answer {q_id!r} confidence ({conf:.6f}) contradicts selected probability "
                f"({probs[selected]:.6f})"
            )
        choice_results[q_id] = ChoiceResult(choice=selected, probabilities=probs, confidence=conf)

    score_results: dict[str, ScoreResult] = {}
    for q_id, score_q in scores.items():
        ans = answers.get(q_id)
        if not isinstance(ans, dict) or ans.get("type") != "score":
            raise DecisionSchemaError(f"Missing or malformed score answer for {q_id!r}")
        expected_score = _parse_finite_float(ans.get("score"), f"answers.{q_id}.score")
        conf = _parse_unit_float(ans.get("confidence"), f"answers.{q_id}.confidence")
        probs_raw = ans.get("probabilities")
        if not isinstance(probs_raw, dict):
            raise DecisionSchemaError(f"Score answer {q_id!r} missing 'probabilities' object")
        expected_idx_keys = {str(i) for i in range(len(score_q.levels))}
        if set(probs_raw.keys()) != expected_idx_keys:
            raise DecisionSchemaError(
                f"Score answer {q_id!r} probabilities keys {sorted(probs_raw.keys())!r} do not match "
                f"expected level indices {sorted(expected_idx_keys)!r}"
            )
        ordered_probs: list[float] = []
        for idx in range(len(score_q.levels)):
            key = str(idx)
            ordered_probs.append(_parse_unit_float(probs_raw[key], f"answers.{q_id}.probabilities.{key}"))
        score_prob_sum = sum(ordered_probs)
        if abs(score_prob_sum - 1.0) > 1e-2:
            raise DecisionSchemaError(
                f"Score answer {q_id!r} probabilities do not sum to 1.0 (sum={score_prob_sum:.6f})"
            )
        max_level_idx = float(len(score_q.levels) - 1)
        if not (0.0 <= expected_score <= max_level_idx):
            raise DecisionSchemaError(
                f"Score answer {q_id!r} expected_score={expected_score!r} outside [0.0, {max_level_idx}]"
            )
        computed_expected = sum(idx * p for idx, p in enumerate(ordered_probs))
        if abs(expected_score - computed_expected) > 1e-2:
            raise DecisionSchemaError(
                f"Score answer {q_id!r} score ({expected_score:.6f}) contradicts probability-weighted "
                f"expectation ({computed_expected:.6f})"
            )
        score_results[q_id] = ScoreResult(
            expected_score=expected_score,
            probabilities=tuple(ordered_probs),
            confidence=conf,
        )

    return DecisionBatchResponse(
        model_version_id=model_version_id,
        nouls=noul_results,
        choices=choice_results,
        scores=score_results,
        input_tokens=input_tokens_raw,
    )


class OpenRouterDecisionClient:
    """Thin single-provider OpenRouter adapter pinned to google/gemini-decision-2."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        sensitivity: Sensitivity | str = Sensitivity.NONSENSITIVE,
        route_id: str = "default",
        endpoint_url: str = OPENROUTER_DECISIONS_URL,
        transport: DecisionTransport | None = None,
        telemetry_path: Path | None = None,
        http_referer: str = "https://github.com/goetics/legion",
        app_title: str = "legion",
    ) -> None:
        self._api_key = api_key
        self._sensitivity = _coerce_sensitivity(sensitivity)
        self._route_id = route_id
        self._endpoint_url = endpoint_url
        self._transport: DecisionTransport = transport if transport is not None else UrllibDecisionTransport()
        self._telemetry = DecisionTelemetryLogger(telemetry_path) if telemetry_path is not None else None
        self._http_referer = http_referer
        self._app_title = app_title

    @property
    def capabilities(self) -> DecisionCapabilities:
        return GEMINI_DECISION_2_CAPABILITIES

    def _emit_telemetry(
        self,
        *,
        route_id: str,
        model_version_id: str,
        input_tokens: int,
        latency_ms: float,
        outcome: str,
        error_code: str | None = None,
    ) -> None:
        if self._telemetry is None:
            return
        event = DecisionTelemetryEvent(
            timestamp_utc=datetime.now(UTC).isoformat().replace("+00:00", "Z"),
            route_id=route_id,
            model_version_id=model_version_id,
            input_tokens=input_tokens,
            latency_ms=round(latency_ms, 3),
            outcome=outcome,
            error_code=error_code,
            provider_surface="openrouter_fallback",
        )
        self._telemetry.append(event)

    def _resolve_api_key(self) -> str:
        key = (
            self._api_key
            if self._api_key is not None
            else load_secret_env(("LEGION_OPENROUTER_API_KEY", "OPENROUTER_API_KEY"))
        )
        if not key or not key.strip():
            raise DecisionAuthError(
                "Missing OpenRouter API key: set LEGION_OPENROUTER_API_KEY or OPENROUTER_API_KEY"
            )
        return key.strip()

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
        effective_route = route_id if route_id is not None else self._route_id
        t0 = time.monotonic()

        try:
            effective_sensitivity = (
                _coerce_sensitivity(sensitivity) if sensitivity is not None else self._sensitivity
            )
            if effective_sensitivity is Sensitivity.LOCAL_ONLY:
                raise SensitivityError(
                    "OpenRouter cloud decision client is forbidden under sensitivity='local_only'"
                )

            validate_decision_batch(
                capabilities=self.capabilities,
                nouls=nouls,
                choices=choices,
                scores=scores,
                timeout_sec=timeout_sec,
            )

            api_key = self._resolve_api_key()
            payload = build_openrouter_request_payload(
                state=state,
                nouls=nouls,
                choices=choices,
                scores=scores,
            )
            headers = {
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                "Accept": "application/json",
                "HTTP-Referer": self._http_referer,
                "X-Title": self._app_title,
            }

            status, raw_body = self._transport.post_json(
                self._endpoint_url,
                headers=headers,
                payload=payload,
                timeout_sec=timeout_sec,
            )
            if status in {401, 403}:
                raise DecisionAuthError(f"OpenRouter decision authentication failed (HTTP {status})")
            if status != 200:
                raise DecisionTransportError(
                    f"OpenRouter decision endpoint returned HTTP {status}", status_code=status
                )

            response = parse_openrouter_response(
                raw_body,
                nouls=nouls,
                choices=choices,
                scores=scores,
            )
        except DecisionError as exc:
            with contextlib.suppress(LegionError, OSError):
                self._emit_telemetry(
                    route_id=effective_route,
                    model_version_id=GEMINI_DECISION_2_SNAPSHOT_ID,
                    input_tokens=0,
                    latency_ms=(time.monotonic() - t0) * 1000.0,
                    outcome="error",
                    error_code=exc.error_code,
                )
            raise

        self._emit_telemetry(
            route_id=effective_route,
            model_version_id=response.model_version_id,
            input_tokens=response.input_tokens,
            latency_ms=(time.monotonic() - t0) * 1000.0,
            outcome="ok",
        )
        return replace(response, provider_surface="openrouter_fallback")
