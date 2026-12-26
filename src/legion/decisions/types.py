"""Core immutable decision models, capabilities, protocol, and pre-call validation."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, Protocol

from legion.domain.errors import (
    EXIT_INVALID_INPUT,
    EXIT_NO_ELIGIBLE_PROVIDER,
    InvalidInputError,
    LegionError,
)

Modality = Literal["text", "image", "audio", "video", "pdf"]

GEMINI_DECISION_2_MODEL_ID = "google/gemini-decision-2"
GEMINI_DECISION_2_SNAPSHOT_ID = "google/gemini-decision-2-20261215"


class DecisionError(LegionError):
    """Base typed error for System One decision operations."""

    error_code: str = "DECISION_ERROR"


class DecisionValidationError(DecisionError, InvalidInputError):
    """Raised when a decision request or allowlist mapping fails deterministic validation."""

    error_code: str = "DECISION_VALIDATION_ERROR"


class CalibrationLockfileError(DecisionError, InvalidInputError):
    """Raised when calibration lockfile verification fails closed."""

    error_code: str = "CALIBRATION_LOCKFILE_ERROR"


class SensitivityError(DecisionError):
    """Raised when a cloud decision call is attempted under local_only sensitivity."""

    exit_code: int = EXIT_NO_ELIGIBLE_PROVIDER
    error_code: str = "SENSITIVITY_VIOLATION"


class DecisionAuthError(DecisionError):
    """Raised on missing credentials or HTTP 401/403 from the decision provider."""

    exit_code: int = EXIT_INVALID_INPUT
    error_code: str = "DECISION_AUTH_ERROR"


class DecisionTransportError(DecisionError):
    """Network or HTTP failure with optional provider status metadata."""

    error_code: str = "DECISION_TRANSPORT_ERROR"

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        error_status: str | None = None,
        error_code: str | None = None,
    ) -> None:
        super().__init__(message, error_code=error_code)
        self.status_code = status_code
        self.error_status = error_status


class DecisionTimeoutError(DecisionTransportError):
    """Raised when a decision provider request exceeds its timeout budget."""

    error_code: str = "DECISION_TIMEOUT"


class DecisionSchemaError(DecisionError):
    """Raised when a provider response violates the verified decision wire schema."""

    error_code: str = "DECISION_SCHEMA_ERROR"


@dataclass(frozen=True)
class DecisionCapabilities:
    provider: Literal["google", "typesafe", "openrouter"]
    model_version_id: str
    native_modalities: frozenset[Modality]
    safe_context_tokens: int
    max_questions_per_request: int
    max_choice_options: int
    max_score_levels: int
    supports_box: bool
    emits_noul_confidence: bool


GEMINI_DECISION_2_CAPABILITIES = DecisionCapabilities(
    provider="openrouter",
    model_version_id=GEMINI_DECISION_2_SNAPSHOT_ID,
    native_modalities=frozenset({"text", "image", "audio", "video", "pdf"}),
    safe_context_tokens=262_144,
    max_questions_per_request=1_000,
    max_choice_options=255,
    max_score_levels=255,
    supports_box=False,
    emits_noul_confidence=True,
)


@dataclass(frozen=True)
class CalibrationLockfile:
    route_id: str
    question_prompt_hash: str
    model_version_id: str
    ece_measured: float
    n_samples: int
    noul_tau_low: float | None = None
    noul_tau_high: float | None = None
    choice_tau_confidence: float | None = None
    score_tau_confidence: float | None = None


@dataclass(frozen=True)
class NoulQuestion:
    instructions: str
    true_criteria: str
    false_criteria: str | None = None


@dataclass(frozen=True)
class ChoiceQuestion:
    instructions: str
    options: Mapping[str, str]


@dataclass(frozen=True)
class ScoreQuestion:
    instructions: str
    levels: Sequence[str]


@dataclass(frozen=True)
class NoulResult:
    probability: float
    derived_confidence: float
    provider_confidence: float | None


@dataclass(frozen=True)
class ChoiceResult:
    choice: str
    probabilities: Mapping[str, float]
    confidence: float


@dataclass(frozen=True)
class ScoreResult:
    expected_score: float
    probabilities: Sequence[float]
    confidence: float


@dataclass(frozen=True)
class DecisionBatchResponse:
    model_version_id: str
    nouls: Mapping[str, NoulResult]
    choices: Mapping[str, ChoiceResult]
    scores: Mapping[str, ScoreResult]
    input_tokens: int
    provider_surface: str | None = None
    failover_reason: str | None = None


class DecisionClient(Protocol):
    @property
    def capabilities(self) -> DecisionCapabilities: ...

    def evaluate(
        self,
        *,
        state: str | Mapping[str, object],
        nouls: Mapping[str, NoulQuestion] = ...,
        choices: Mapping[str, ChoiceQuestion] = ...,
        scores: Mapping[str, ScoreQuestion] = ...,
        timeout_sec: float = 10.0,
    ) -> DecisionBatchResponse: ...


def validate_decision_batch(
    *,
    capabilities: DecisionCapabilities,
    nouls: Mapping[str, NoulQuestion] | None = None,
    choices: Mapping[str, ChoiceQuestion] | None = None,
    scores: Mapping[str, ScoreQuestion] | None = None,
    timeout_sec: float = 10.0,
) -> None:
    """Deterministically validate a decision batch against provider capabilities and safety invariants."""
    if not math.isfinite(timeout_sec) or timeout_sec <= 0.0:
        raise DecisionValidationError("timeout_sec must be a positive finite number")

    nouls_map = nouls or {}
    choices_map = choices or {}
    scores_map = scores or {}

    total_questions = len(nouls_map) + len(choices_map) + len(scores_map)
    if total_questions == 0:
        raise DecisionValidationError("Decision batch must contain at least one question")
    if total_questions > capabilities.max_questions_per_request:
        raise DecisionValidationError(
            f"Decision batch has {total_questions} questions, exceeding "
            f"max_questions_per_request={capabilities.max_questions_per_request}"
        )

    seen_ids: set[str] = set()
    for q_id in (*nouls_map.keys(), *choices_map.keys(), *scores_map.keys()):
        if not q_id or not q_id.strip():
            raise DecisionValidationError("Question IDs must be non-empty strings")
        if q_id in seen_ids:
            raise DecisionValidationError(f"Duplicate question ID across primitives: {q_id!r}")
        seen_ids.add(q_id)

    for q_id, noul in nouls_map.items():
        if not noul.instructions.strip():
            raise DecisionValidationError(f"Noul question {q_id!r} requires non-empty instructions")
        if not noul.true_criteria.strip():
            raise DecisionValidationError(f"Noul question {q_id!r} requires non-empty true_criteria")
        if noul.false_criteria is not None and not noul.false_criteria.strip():
            raise DecisionValidationError(f"Noul question {q_id!r} false_criteria cannot be blank")

    for q_id, choice in choices_map.items():
        if not choice.instructions.strip():
            raise DecisionValidationError(f"Choice question {q_id!r} requires non-empty instructions")
        if "other" not in choice.options:
            raise DecisionValidationError(
                f"Choice question {q_id!r} must include mandatory 'other' fallback option"
            )
        if len(choice.options) < 2:
            raise DecisionValidationError(
                f"Choice question {q_id!r} must include at least 2 options (including 'other')"
            )
        if len(choice.options) > capabilities.max_choice_options:
            raise DecisionValidationError(
                f"Choice question {q_id!r} has {len(choice.options)} options, exceeding "
                f"max_choice_options={capabilities.max_choice_options}"
            )
        for opt_key, opt_desc in choice.options.items():
            if not opt_key.strip() or not opt_desc.strip():
                raise DecisionValidationError(f"Choice question {q_id!r} has empty option key or description")

    for q_id, score in scores_map.items():
        if not score.instructions.strip():
            raise DecisionValidationError(f"Score question {q_id!r} requires non-empty instructions")
        if len(score.levels) < 2:
            raise DecisionValidationError(f"Score question {q_id!r} must define at least 2 levels")
        if len(score.levels) > capabilities.max_score_levels:
            raise DecisionValidationError(
                f"Score question {q_id!r} has {len(score.levels)} levels, exceeding "
                f"max_score_levels={capabilities.max_score_levels}"
            )
        for idx, level in enumerate(score.levels):
            if not level.strip():
                raise DecisionValidationError(f"Score question {q_id!r} level {idx} cannot be blank")


def compute_questions_hash(
    *,
    nouls: Mapping[str, NoulQuestion] | None = None,
    choices: Mapping[str, ChoiceQuestion] | None = None,
    scores: Mapping[str, ScoreQuestion] | None = None,
) -> str:
    """Compute a deterministic SHA-256 hash over canonicalized question criteria."""
    canonical = {
        "nouls": {
            q_id: {
                "instructions": q.instructions,
                "true_criteria": q.true_criteria,
                "false_criteria": q.false_criteria,
            }
            for q_id, q in sorted((nouls or {}).items())
        },
        "choices": {
            q_id: {
                "instructions": q.instructions,
                "options": dict(sorted(q.options.items())),
            }
            for q_id, q in sorted((choices or {}).items())
        },
        "scores": {
            q_id: {
                "instructions": q.instructions,
                "levels": list(q.levels),
            }
            for q_id, q in sorted((scores or {}).items())
        },
    }
    encoded = json.dumps(canonical, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def compute_state_hash(state: str | Mapping[str, object]) -> str:
    """Compute a deterministic SHA-256 hash over a decision state payload."""
    try:
        encoded = json.dumps(state, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise DecisionValidationError(f"Decision state must be JSON-serializable: {exc}") from exc
    return hashlib.sha256(encoded).hexdigest()
