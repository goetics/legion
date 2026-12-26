from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace

import pytest

from legion.decisions.gates import (
    CachedDecisionClient,
    DecisionReplayCache,
    GateOutcome,
    evaluate_choice_gate,
    evaluate_noul_gate,
    evaluate_score_gate,
)
from legion.decisions.types import (
    GEMINI_DECISION_2_CAPABILITIES,
    GEMINI_DECISION_2_SNAPSHOT_ID,
    CalibrationLockfile,
    CalibrationLockfileError,
    ChoiceQuestion,
    ChoiceResult,
    DecisionBatchResponse,
    DecisionCapabilities,
    DecisionSchemaError,
    DecisionValidationError,
    NoulQuestion,
    NoulResult,
    ScoreQuestion,
    ScoreResult,
)

ROUTE_ID = "merge-gate"
PROMPT_HASH = "a" * 64


def _lockfile() -> CalibrationLockfile:
    return CalibrationLockfile(
        route_id=ROUTE_ID,
        question_prompt_hash=PROMPT_HASH,
        model_version_id=GEMINI_DECISION_2_SNAPSHOT_ID,
        ece_measured=0.02,
        n_samples=150,
        noul_tau_low=0.20,
        noul_tau_high=0.80,
        choice_tau_confidence=0.85,
        score_tau_confidence=0.70,
    )


def test_noul_gate_three_band_semantics() -> None:
    lf = _lockfile()
    ctx = {
        "route_id": ROUTE_ID,
        "question_prompt_hash": PROMPT_HASH,
        "model_version_id": GEMINI_DECISION_2_SNAPSHOT_ID,
    }
    high = evaluate_noul_gate(NoulResult(0.80, 0.60, 0.80), lf, **ctx)
    assert high.outcome is GateOutcome.ACCEPT

    low = evaluate_noul_gate(NoulResult(0.20, 0.60, 0.80), lf, **ctx)
    assert low.outcome is GateOutcome.REJECT

    mid = evaluate_noul_gate(NoulResult(0.55, 0.10, 0.55), lf, **ctx)
    assert mid.outcome is GateOutcome.ESCALATE


def test_all_gates_enforce_full_lockfile_verification() -> None:
    lf = _lockfile()
    bad_ece = replace(lf, ece_measured=0.9, n_samples=1)
    ctx = {
        "route_id": ROUTE_ID,
        "question_prompt_hash": PROMPT_HASH,
        "model_version_id": GEMINI_DECISION_2_SNAPSHOT_ID,
    }

    with pytest.raises(CalibrationLockfileError):
        evaluate_noul_gate(NoulResult(0.95, 0.90, 0.95), bad_ece, **ctx)

    with pytest.raises(CalibrationLockfileError):
        evaluate_choice_gate(
            ChoiceResult("merge", {"merge": 0.95, "other": 0.05}, 0.95),
            bad_ece,
            allowed_handlers={"merge": "M"},
            **ctx,
        )

    with pytest.raises(CalibrationLockfileError):
        evaluate_score_gate(ScoreResult(1.9, (0.05, 0.05, 0.90), 0.90), bad_ece, **ctx)

    # Mismatched model_version_id must also fail closed in gates.
    with pytest.raises(CalibrationLockfileError):
        evaluate_noul_gate(
            NoulResult(0.95, 0.90, 0.95),
            lf,
            route_id=ROUTE_ID,
            question_prompt_hash=PROMPT_HASH,
            model_version_id="google/gemini-decision-2-20270101",
        )


def test_noul_gate_requires_lockfile_thresholds() -> None:
    lf = replace(_lockfile(), noul_tau_low=None, noul_tau_high=None)
    with pytest.raises(CalibrationLockfileError):
        evaluate_noul_gate(
            NoulResult(0.95, 0.90, 0.95),
            lf,
            route_id=ROUTE_ID,
            question_prompt_hash=PROMPT_HASH,
            model_version_id=GEMINI_DECISION_2_SNAPSHOT_ID,
        )


def test_choice_gate_other_precedence_and_never_rejects_low_confidence() -> None:
    lf = _lockfile()
    handlers = {"merge": "HANDLE_MERGE", "retry": "HANDLE_RETRY"}
    ctx = {
        "route_id": ROUTE_ID,
        "question_prompt_hash": PROMPT_HASH,
        "model_version_id": GEMINI_DECISION_2_SNAPSHOT_ID,
    }

    # Even at confidence=1.0, choice == "other" MUST escalate.
    other_res = ChoiceResult(choice="other", probabilities={"other": 1.0, "merge": 0.0}, confidence=1.0)
    other_dec = evaluate_choice_gate(
        other_res, lf, allowed_handlers={**handlers, "other": "FORBIDDEN"}, **ctx
    )
    assert other_dec.outcome is GateOutcome.ESCALATE
    assert other_dec.handler is None

    # Low winning confidence MUST escalate (NEVER REJECT).
    low_res = ChoiceResult(
        choice="merge",
        probabilities={"merge": 0.50, "retry": 0.40, "other": 0.10},
        confidence=0.50,
    )
    low_dec = evaluate_choice_gate(low_res, lf, allowed_handlers=handlers, **ctx)
    assert low_dec.outcome is GateOutcome.ESCALATE
    assert low_dec.handler is None

    # High confidence on allowlisted label maps strictly through allowlist.
    ok_res = ChoiceResult(
        choice="merge",
        probabilities={"merge": 0.95, "retry": 0.03, "other": 0.02},
        confidence=0.95,
    )
    ok_dec = evaluate_choice_gate(ok_res, lf, allowed_handlers=handlers, **ctx)
    assert ok_dec.outcome is GateOutcome.ACCEPT
    assert ok_dec.handler == "HANDLE_MERGE"


def test_choice_gate_fails_closed_on_unallowlisted_label() -> None:
    lf = _lockfile()
    res = ChoiceResult(
        choice="exec_shell",
        probabilities={"exec_shell": 0.99, "other": 0.01},
        confidence=0.99,
    )
    with pytest.raises(DecisionValidationError):
        evaluate_choice_gate(
            res,
            lf,
            route_id=ROUTE_ID,
            question_prompt_hash=PROMPT_HASH,
            model_version_id=GEMINI_DECISION_2_SNAPSHOT_ID,
            allowed_handlers={"merge": "HANDLE_MERGE"},
        )


def test_score_gate_requires_confidence_floor() -> None:
    lf = _lockfile()
    ctx = {
        "route_id": ROUTE_ID,
        "question_prompt_hash": PROMPT_HASH,
        "model_version_id": GEMINI_DECISION_2_SNAPSHOT_ID,
    }
    low_conf = evaluate_score_gate(
        ScoreResult(expected_score=1.8, probabilities=(0.4, 0.1, 0.5), confidence=0.69),
        lf,
        **ctx,
    )
    assert low_conf.outcome is GateOutcome.ESCALATE

    high_conf = evaluate_score_gate(
        ScoreResult(expected_score=1.8, probabilities=(0.05, 0.10, 0.85), confidence=0.70),
        lf,
        **ctx,
    )
    assert high_conf.outcome is GateOutcome.ACCEPT
    assert high_conf.expected_score == pytest.approx(1.8)


class _CountingFakeDecisionClient:
    def __init__(
        self,
        caps: DecisionCapabilities = GEMINI_DECISION_2_CAPABILITIES,
        *,
        response_model_id: str | None = None,
    ) -> None:
        self._caps = caps
        self._response_model_id = response_model_id or caps.model_version_id
        self.calls = 0

    @property
    def capabilities(self) -> DecisionCapabilities:
        return self._caps

    def evaluate(
        self,
        *,
        state: str | Mapping[str, object],
        nouls: Mapping[str, NoulQuestion] = {},
        choices: Mapping[str, ChoiceQuestion] = {},
        scores: Mapping[str, ScoreQuestion] = {},
        timeout_sec: float = 10.0,
    ) -> DecisionBatchResponse:
        self.calls += 1
        return DecisionBatchResponse(
            model_version_id=self._response_model_id,
            nouls={k: NoulResult(0.9, 0.8, 0.9) for k in nouls},
            choices={},
            scores={},
            input_tokens=42,
        )


def test_replay_cache_hits_on_identical_tuple_and_respects_bound() -> None:
    fake = _CountingFakeDecisionClient()
    cache = DecisionReplayCache(max_entries=2)
    cached_client = CachedDecisionClient(fake, cache=cache)
    nouls = {"ok": NoulQuestion(instructions="Check", true_criteria="x == 1")}

    r1 = cached_client.evaluate(state={"a": 1, "b": 2}, nouls=nouls)
    r2 = cached_client.evaluate(state={"b": 2, "a": 1}, nouls=nouls)
    assert r1 == r2
    assert fake.calls == 1
    assert len(cache) == 1

    # Different state misses cache.
    cached_client.evaluate(state={"a": 2}, nouls=nouls)
    assert fake.calls == 2
    assert len(cache) == 2

    # Third distinct state evicts oldest entry, keeping cache bounded at max_entries=2.
    cached_client.evaluate(state={"a": 3}, nouls=nouls)
    assert fake.calls == 3
    assert len(cache) == 2

    # Different model_version_id uses a distinct cache key.
    other_fake = _CountingFakeDecisionClient(
        replace(GEMINI_DECISION_2_CAPABILITIES, model_version_id="google/gemini-decision-2-20270101")
    )
    other_cached = CachedDecisionClient(other_fake, cache=cache)
    other_cached.evaluate(state={"a": 3}, nouls=nouls)
    assert other_fake.calls == 1

    # Response snapshot mismatch against capabilities must fail closed and not populate cache.
    drift_fake = _CountingFakeDecisionClient(response_model_id="google/gemini-decision-2-drifted")
    drift_cached = CachedDecisionClient(drift_fake, cache=DecisionReplayCache())
    with pytest.raises(DecisionSchemaError):
        drift_cached.evaluate(state={"a": 99}, nouls=nouls)
    assert len(drift_cached.cache) == 0
