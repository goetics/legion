"""Google direct and OpenRouter transports for programmatic Gemini requests."""

from __future__ import annotations

import contextlib
import http.client
import json
import math
import re
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from legion.config import GeminiRoutingMode, load_config, load_secret_env, validate_gemini_routing_mode
from legion.decisions.openrouter import (
    DecisionTelemetryEvent,
    DecisionTelemetryLogger,
    UrllibDecisionTransport,
    _coerce_sensitivity,
)
from legion.decisions.openrouter import DecisionTransport as JsonHttpTransport
from legion.decisions.types import (
    DecisionAuthError,
    DecisionBatchResponse,
    DecisionError,
    DecisionSchemaError,
    DecisionTimeoutError,
    DecisionTransportError,
    DecisionValidationError,
    SensitivityError,
)
from legion.domain.errors import LegionError
from legion.domain.models import Sensitivity

__all__ = [
    "GeminiApiClient",
    "GeminiApiResponse",
    "GeminiRoutingMode",
    "GeminiTelemetryEvent",
    "GeminiTelemetryLogger",
    "JsonHttpTransport",
    "ProviderSurface",
]

ProviderSurface = Literal["agy_harness", "google_direct", "openrouter_fallback"]
GOOGLE_MODELS_URL = "https://generativelanguage.googleapis.com/v1beta/models"
OPENROUTER_CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"


@dataclass(frozen=True)
class GeminiApiResponse:
    text: str
    model_version_id: str
    input_tokens: int
    output_tokens: int
    provider_surface: str | None = None
    failover_reason: str | None = None


@dataclass(frozen=True)
class GeminiTelemetryEvent(DecisionTelemetryEvent):
    output_tokens: int = 0

    def to_record(self) -> dict[str, Any]:
        return {**super().to_record(), "output_tokens": self.output_tokens}


class GeminiTelemetryLogger(DecisionTelemetryLogger):
    """Reuse the bounded, single-write O_APPEND JSONL writer."""


def google_api_key() -> str:
    key = load_secret_env(("GEMINI_API_KEY", "GOOGLE_API_KEY"))
    if not key:
        raise DecisionAuthError("Missing Google API key", error_code="missing_google_api_key")
    return key


def _google_error_status(body: str) -> str | None:
    with contextlib.suppress(json.JSONDecodeError):
        parsed = json.loads(body)
        if isinstance(parsed, dict):
            error = parsed.get("error", parsed)
            if isinstance(error, dict):
                status = error.get("status")
                message = error.get("message")
                if isinstance(message, str) and re.search(
                    r"\b(?:model|endpoint)\b[^.\n]*\bnot offered\b", message, re.IGNORECASE
                ):
                    return "MODEL_NOT_OFFERED"
                if isinstance(status, str):
                    return status
    return None


def _failover_reason(exc: DecisionError) -> str | None:
    if isinstance(exc, DecisionAuthError) and exc.error_code == "missing_google_api_key":
        return exc.error_code
    if not isinstance(exc, DecisionTransportError):
        return None
    status = exc.status_code
    if status in {400, 401, 403, 200}:
        return None
    if status == 402 or (status is not None and 500 <= status < 600):
        return f"google_http_{status}"
    if status == 404 or exc.error_status in {"MODEL_NOT_OFFERED", "ENDPOINT_NOT_OFFERED"}:
        return "google_model_not_offered"
    if exc.error_status == "RESOURCE_EXHAUSTED":
        return "google_resource_exhausted"
    if status == 429:
        return "google_rate_limited"
    if isinstance(exc, DecisionTimeoutError):
        return "google_timeout"
    return "google_transport_error" if status is None else None


def post_json(
    transport: JsonHttpTransport,
    url: str,
    *,
    headers: Mapping[str, str],
    payload: Mapping[str, object],
    timeout_sec: float,
) -> dict[str, Any]:
    try:
        status, body = transport.post_json(
            url,
            headers={"Content-Type": "application/json", "Accept": "application/json", **headers},
            payload=payload,
            timeout_sec=timeout_sec,
        )
    except TimeoutError as exc:
        raise DecisionTimeoutError("Gemini request timed out") from exc
    except (OSError, http.client.HTTPException) as exc:
        raise DecisionTransportError("Gemini transport failure") from exc
    if status in {401, 403}:
        raise DecisionAuthError(f"Gemini authentication failed (HTTP {status})")
    if status != 200:
        raise DecisionTransportError(
            f"Gemini endpoint returned HTTP {status}",
            status_code=status,
            error_status=_google_error_status(body),
        )
    try:
        parsed = json.loads(body)
    except json.JSONDecodeError as exc:
        raise DecisionSchemaError("Invalid Gemini response JSON") from exc
    if not isinstance(parsed, dict):
        raise DecisionSchemaError("Gemini response must be an object")
    return parsed


def route_gemini[Response: (GeminiApiResponse, DecisionBatchResponse)](
    *,
    routing_mode: GeminiRoutingMode | None,
    sensitivity: Sensitivity | str,
    call_sensitivity: Sensitivity | str | None,
    route_id: str,
    model_version_id: str,
    telemetry: GeminiTelemetryLogger | None,
    direct: Callable[[], Response],
    openrouter: Callable[[], Response] | None = None,
) -> Response:
    """Apply the same retry allowlist and emit one record for the logical call."""
    start = time.monotonic()
    surface: ProviderSurface = "google_direct"
    reason = None
    error_code = None
    response: Response | None = None
    try:
        if _coerce_sensitivity(sensitivity) is Sensitivity.LOCAL_ONLY or (
            call_sensitivity is not None and _coerce_sensitivity(call_sensitivity) is Sensitivity.LOCAL_ONLY
        ):
            raise SensitivityError("Gemini cloud access is forbidden under local_only")
        mode = (
            validate_gemini_routing_mode(routing_mode)
            if routing_mode is not None
            else load_config().gemini_routing_mode
        )
        if mode == "direct_only":
            response = direct()
        elif mode == "direct_first":
            try:
                response = direct()
            except DecisionError as exc:
                reason = _failover_reason(exc)
                if reason is None:
                    raise
        if response is None:
            if openrouter is None:
                raise DecisionValidationError("No OpenRouter transport selected")
            surface = "openrouter_fallback"
            response = openrouter()
        return replace(response, provider_surface=surface, failover_reason=reason)
    except LegionError as exc:
        error_code = exc.error_code
        raise
    finally:
        if telemetry is not None:
            event = GeminiTelemetryEvent(
                timestamp_utc=datetime.now(UTC).isoformat().replace("+00:00", "Z"),
                route_id=route_id,
                model_version_id=response.model_version_id if response else model_version_id,
                input_tokens=response.input_tokens if response else 0,
                output_tokens=response.output_tokens if isinstance(response, GeminiApiResponse) else 0,
                latency_ms=round((time.monotonic() - start) * 1000, 3),
                outcome="ok" if response else "error",
                error_code=error_code,
                provider_surface=surface,
                failover_reason=reason,
            )
            if response is None:
                with contextlib.suppress(LegionError, OSError):
                    telemetry.append(event)
            else:
                telemetry.append(event)


def _parse_generation(
    data: dict[str, Any], *, model: str, direct: bool, structured: bool
) -> GeminiApiResponse:
    try:
        if direct:
            parts = data["candidates"][0]["content"]["parts"]
            text = "".join(part["text"] for part in parts if not part.get("thought"))
            version = data.get("modelVersion", model)
            usage = data.get("usageMetadata", {})
            input_tokens = usage.get("promptTokenCount", 0)
            output_tokens = usage.get("candidatesTokenCount", 0)
        else:
            text = data["choices"][0]["message"]["content"]
            version = data.get("model", model)
            usage = data.get("usage", {})
            input_tokens = usage.get("prompt_tokens", 0)
            output_tokens = usage.get("completion_tokens", 0)
        if structured:
            json.loads(text)
    except (AttributeError, IndexError, KeyError, TypeError, json.JSONDecodeError) as exc:
        raise DecisionSchemaError("Malformed Gemini generation response") from exc
    if not isinstance(text, str) or not text.strip():
        raise DecisionSchemaError("Missing Gemini response text")
    if not isinstance(version, str) or not re.fullmatch(r"(?:google/)?gemini-[a-zA-Z0-9._-]+", version):
        raise DecisionSchemaError("Invalid Gemini model version")
    if any(type(count) is not int or count < 0 for count in (input_tokens, output_tokens)):
        raise DecisionSchemaError("Invalid Gemini token count")
    return GeminiApiResponse(text, version, input_tokens, output_tokens)


class GeminiApiClient:
    def __init__(
        self,
        *,
        transport: JsonHttpTransport | None = None,
        routing_mode: GeminiRoutingMode | None = None,
        telemetry_path: Path | None = None,
        sensitivity: Sensitivity | str = Sensitivity.NONSENSITIVE,
        route_id: str = "default",
    ) -> None:
        self._transport = transport if transport is not None else UrllibDecisionTransport()
        self._routing_mode = routing_mode
        self._telemetry = GeminiTelemetryLogger(telemetry_path) if telemetry_path is not None else None
        self._sensitivity = sensitivity
        self._route_id = route_id

    def generate(
        self,
        *,
        model: str,
        prompt: str,
        response_schema: Mapping[str, object] | None = None,
        schema_name: str = "response",
        thinking_effort: str | None = None,
        max_tokens: int | None = None,
        timeout_sec: float = 10.0,
        sensitivity: Sensitivity | str | None = None,
        route_id: str | None = None,
    ) -> GeminiApiResponse:
        def request(*, direct: bool) -> GeminiApiResponse:
            if not re.fullmatch(r"google/gemini-[a-zA-Z0-9._-]+", model):
                raise DecisionValidationError("Expected a google/gemini-* model")
            if not math.isfinite(timeout_sec) or timeout_sec <= 0:
                raise DecisionValidationError("timeout_sec must be positive and finite")
            if thinking_effort not in (None, "low", "medium", "high", "xhigh"):
                raise DecisionValidationError("Invalid thinking_effort")
            if max_tokens is not None and (type(max_tokens) is not int or max_tokens <= 0):
                raise DecisionValidationError("max_tokens must be a positive integer")
            payload: dict[str, object]
            if direct:
                bare_model = model.removeprefix("google/")
                url = f"{GOOGLE_MODELS_URL}/{bare_model}:generateContent"
                headers = {"x-goog-api-key": google_api_key()}
                payload = {"contents": [{"role": "user", "parts": [{"text": prompt}]}]}
                generation: dict[str, object] = {}
                if response_schema is not None:
                    generation.update(responseMimeType="application/json", responseSchema=response_schema)
                if thinking_effort is not None:
                    generation["thinkingConfig"] = {"thinkingLevel": thinking_effort}
                if max_tokens is not None:
                    generation["maxOutputTokens"] = max_tokens
                if generation:
                    payload["generationConfig"] = generation
            else:
                url = OPENROUTER_CHAT_URL
                key = load_secret_env(("LEGION_OPENROUTER_API_KEY", "OPENROUTER_API_KEY"))
                if not key:
                    raise DecisionAuthError("Missing OpenRouter API key")
                headers = {"Authorization": f"Bearer {key}"}
                provider: dict[str, object] = {"data_collection": "deny"}
                payload = {
                    "model": model,
                    "messages": [{"role": "user", "content": prompt}],
                    "provider": provider,
                }
                if response_schema is not None:
                    provider["require_parameters"] = True
                    payload["response_format"] = {
                        "type": "json_schema",
                        "json_schema": {"name": schema_name, "strict": True, "schema": response_schema},
                    }
                if thinking_effort is not None:
                    payload["reasoning"] = {"effort": thinking_effort}
                if max_tokens is not None:
                    payload["max_tokens"] = max_tokens
            data = post_json(self._transport, url, headers=headers, payload=payload, timeout_sec=timeout_sec)
            return _parse_generation(data, model=model, direct=direct, structured=response_schema is not None)

        return route_gemini(
            routing_mode=self._routing_mode,
            sensitivity=self._sensitivity,
            call_sensitivity=sensitivity,
            route_id=self._route_id if route_id is None else route_id,
            model_version_id=model,
            telemetry=self._telemetry,
            direct=lambda: request(direct=True),
            openrouter=lambda: request(direct=False),
        )

    generate_content = generate
