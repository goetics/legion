"""Primitive-specific confidence gates and deterministic local replay cache."""

from __future__ import annotations

import math
import threading
from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum

from legion.decisions.lockfile import verify_lockfile
from legion.decisions.types import (
    CalibrationLockfile,
    CalibrationLockfileError,
    ChoiceQuestion,
    ChoiceResult,
    DecisionBatchResponse,
    DecisionCapabilities,
    DecisionClient,
    DecisionSchemaError,
    DecisionValidationError,
    NoulQuestion,
    NoulResult,
    ScoreQuestion,
    ScoreResult,
    compute_questions_hash,
    compute_state_hash,
    validate_decision_batch,
)

ReplayCacheKey = tuple[str, str, str]


class GateOutcome(StrEnum):
    ACCEPT = "ACCEPT"
    REJECT = "REJECT"
    ESCALATE = "ESCALATE"


@dataclass(frozen=True)
class NoulGateDecision:
    outcome: GateOutcome
    probability: float
    tau_low: float
    tau_high: float


@dataclass(frozen=True)
class ChoiceGateDecision[T]:
    outcome: GateOutcome
    choice: str
    confidence: float
    tau_confidence: float
    handler: T | None


@dataclass(frozen=True)
class ScoreGateDecision:
    outcome: GateOutcome
    expected_score: float
    confidence: float
    tau_confidence: float


def _require_unit_float(value: float, field_name: str, *, is_lockfile: bool) -> float:
    if isinstance(value, bool) or not math.isfinite(value) or not (0.0 <= value <= 1.0):
        err_cls = CalibrationLockfileError if is_lockfile else DecisionSchemaError
        raise err_cls(f"{field_name} must be a finite float in [0.0, 1.0], got {value!r}")
    return float(value)


def evaluate_noul_gate(
    result: NoulResult,
    lockfile: CalibrationLockfile,
    *,
    route_id: str,
    question_prompt_hash: str,
    model_version_id: str,
) -> NoulGateDecision:
    """Verify lockfile and apply 3-band binary noul gating."""
    verify_lockfile(
        lockfile,
        route_id=route_id,
        question_prompt_hash=question_prompt_hash,
        model_version_id=model_version_id,
    )
    if lockfile.noul_tau_low is None or lockfile.noul_tau_high is None:
        raise CalibrationLockfileError(
            "Lockfile must define both noul_tau_low and noul_tau_high for noul gating"
        )
    tau_low = _require_unit_float(lockfile.noul_tau_low, "noul_tau_low", is_lockfile=True)
    tau_high = _require_unit_float(lockfile.noul_tau_high, "noul_tau_high", is_lockfile=True)
    if tau_low >= tau_high:
        raise CalibrationLockfileError(
            f"noul_tau_low ({tau_low}) must be strictly less than noul_tau_high ({tau_high})"
        )

    prob = _require_unit_float(result.probability, "NoulResult.probability", is_lockfile=False)
    if prob >= tau_high:
        outcome = GateOutcome.ACCEPT
    elif prob <= tau_low:
        outcome = GateOutcome.REJECT
    else:
        outcome = GateOutcome.ESCALATE

    return NoulGateDecision(outcome=outcome, probability=prob, tau_low=tau_low, tau_high=tau_high)


def evaluate_choice_gate[T](
    result: ChoiceResult,
    lockfile: CalibrationLockfile,
    *,
    route_id: str,
    question_prompt_hash: str,
    model_version_id: str,
    allowed_handlers: Mapping[str, T],
) -> ChoiceGateDecision[T]:
    """Verify lockfile and apply 2-band choice gating with mandatory 'other' precedence."""
    verify_lockfile(
        lockfile,
        route_id=route_id,
        question_prompt_hash=question_prompt_hash,
        model_version_id=model_version_id,
    )
    if lockfile.choice_tau_confidence is None:
        raise CalibrationLockfileError("Lockfile must define choice_tau_confidence for choice gating")
    tau_conf = _require_unit_float(lockfile.choice_tau_confidence, "choice_tau_confidence", is_lockfile=True)
    confidence = _require_unit_float(result.confidence, "ChoiceResult.confidence", is_lockfile=False)

    # Mandatory 'other' precedence and 2-band abstention: NEVER auto-reject on low p_max.
    if result.choice == "other" or confidence < tau_conf:
        return ChoiceGateDecision(
            outcome=GateOutcome.ESCALATE,
            choice=result.choice,
            confidence=confidence,
            tau_confidence=tau_conf,
            handler=None,
        )

    if result.choice not in allowed_handlers:
        raise DecisionValidationError(
            f"Accepted choice label {result.choice!r} is not in caller closed allowlist"
        )

    return ChoiceGateDecision(
        outcome=GateOutcome.ACCEPT,
        choice=result.choice,
        confidence=confidence,
        tau_confidence=tau_conf,
        handler=allowed_handlers[result.choice],
    )


def evaluate_score_gate(
    result: ScoreResult,
    lockfile: CalibrationLockfile,
    *,
    route_id: str,
    question_prompt_hash: str,
    model_version_id: str,
) -> ScoreGateDecision:
    """Verify lockfile and require spread-aware confidence >= score_tau_confidence."""
    verify_lockfile(
        lockfile,
        route_id=route_id,
        question_prompt_hash=question_prompt_hash,
        model_version_id=model_version_id,
    )
    if lockfile.score_tau_confidence is None:
        raise CalibrationLockfileError("Lockfile must define score_tau_confidence for score gating")
    tau_conf = _require_unit_float(lockfile.score_tau_confidence, "score_tau_confidence", is_lockfile=True)
    confidence = _require_unit_float(result.confidence, "ScoreResult.confidence", is_lockfile=False)
    if isinstance(result.expected_score, bool) or not math.isfinite(result.expected_score):
        raise DecisionSchemaError(f"ScoreResult.expected_score must be finite, got {result.expected_score!r}")

    outcome = GateOutcome.ACCEPT if confidence >= tau_conf else GateOutcome.ESCALATE
    return ScoreGateDecision(
        outcome=outcome,
        expected_score=float(result.expected_score),
        confidence=confidence,
        tau_confidence=tau_conf,
    )


class DecisionReplayCache:
    """Bounded thread-safe LRU cache keyed by (state_hash, questions_hash, model_version_id)."""

    def __init__(self, *, max_entries: int = 1024) -> None:
        if isinstance(max_entries, bool) or max_entries < 1:
            raise DecisionValidationError(f"max_entries must be >= 1, got {max_entries!r}")
        self._max_entries = max_entries
        self._entries: OrderedDict[ReplayCacheKey, DecisionBatchResponse] = OrderedDict()
        self._lock = threading.Lock()

    @property
    def max_entries(self) -> int:
        return self._max_entries

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    def get(self, key: ReplayCacheKey) -> DecisionBatchResponse | None:
        with self._lock:
            value = self._entries.get(key)
            if value is not None:
                self._entries.move_to_end(key)
            return value

    def put(self, key: ReplayCacheKey, response: DecisionBatchResponse) -> None:
        with self._lock:
            self._entries[key] = response
            self._entries.move_to_end(key)
            while len(self._entries) > self._max_entries:
                self._entries.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()


class CachedDecisionClient:
    """DecisionClient wrapper enforcing deterministic local replay caching."""

    def __init__(self, client: DecisionClient, cache: DecisionReplayCache | None = None) -> None:
        self._client = client
        self._cache = cache if cache is not None else DecisionReplayCache()

    @property
    def capabilities(self) -> DecisionCapabilities:
        return self._client.capabilities

    @property
    def cache(self) -> DecisionReplayCache:
        return self._cache

    def evaluate(
        self,
        *,
        state: str | Mapping[str, object],
        nouls: Mapping[str, NoulQuestion] = {},
        choices: Mapping[str, ChoiceQuestion] = {},
        scores: Mapping[str, ScoreQuestion] = {},
        timeout_sec: float = 10.0,
    ) -> DecisionBatchResponse:
        validate_decision_batch(
            capabilities=self._client.capabilities,
            nouls=nouls,
            choices=choices,
            scores=scores,
            timeout_sec=timeout_sec,
        )
        key: ReplayCacheKey = (
            compute_state_hash(state),
            compute_questions_hash(nouls=nouls, choices=choices, scores=scores),
            self._client.capabilities.model_version_id,
        )
        cached = self._cache.get(key)
        if cached is not None:
            return cached

        response = self._client.evaluate(
            state=state,
            nouls=nouls,
            choices=choices,
            scores=scores,
            timeout_sec=timeout_sec,
        )
        if response.model_version_id != self._client.capabilities.model_version_id:
            raise DecisionSchemaError(
                "Provider response model_version_id mismatch against client capabilities: "
                f"expected {self._client.capabilities.model_version_id!r}, got {response.model_version_id!r}"
            )
        self._cache.put(key, response)
        return response
