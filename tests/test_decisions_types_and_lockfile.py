from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from legion.decisions.lockfile import (
    MAX_CALIBRATION_ECE,
    MIN_CALIBRATION_SAMPLES,
    load_lockfile,
    lockfile_filename,
    verify_lockfile,
    write_lockfile,
)
from legion.decisions.types import (
    GEMINI_DECISION_2_CAPABILITIES,
    GEMINI_DECISION_2_MODEL_ID,
    CalibrationLockfile,
    CalibrationLockfileError,
    ChoiceQuestion,
    DecisionValidationError,
    NoulQuestion,
    ScoreQuestion,
    compute_questions_hash,
    compute_state_hash,
    validate_decision_batch,
)


def _sample_batch() -> tuple[dict[str, NoulQuestion], dict[str, ChoiceQuestion], dict[str, ScoreQuestion]]:
    nouls = {
        "is_green": NoulQuestion(
            instructions="Check whether tests passed.",
            true_criteria="exit_code == 0 and tests_failed == 0",
            false_criteria="exit_code != 0 or tests_failed > 0",
        )
    }
    choices = {
        "next_action": ChoiceQuestion(
            instructions="Pick the next workflow action.",
            options={
                "merge": "All gates passed.",
                "retry": "Transient test failure.",
                "other": "None of the above.",
            },
        )
    }
    scores = {
        "readiness": ScoreQuestion(
            instructions="Rate merge readiness.",
            levels=("not_ready", "needs_review", "ready"),
        )
    }
    return nouls, choices, scores


def test_validate_decision_batch_accepts_valid_inputs() -> None:
    nouls, choices, scores = _sample_batch()
    validate_decision_batch(
        capabilities=GEMINI_DECISION_2_CAPABILITIES,
        nouls=nouls,
        choices=choices,
        scores=scores,
    )


def test_validate_decision_batch_rejects_empty_and_over_limit() -> None:
    with pytest.raises(DecisionValidationError):
        validate_decision_batch(capabilities=GEMINI_DECISION_2_CAPABILITIES)

    caps = replace(GEMINI_DECISION_2_CAPABILITIES, max_questions_per_request=2)
    nouls, choices, scores = _sample_batch()
    with pytest.raises(DecisionValidationError):
        validate_decision_batch(capabilities=caps, nouls=nouls, choices=choices, scores=scores)


def test_validate_decision_batch_rejects_duplicate_ids_across_primitives() -> None:
    nouls = {"dup": NoulQuestion(instructions="A", true_criteria="B")}
    choices = {
        "dup": ChoiceQuestion(instructions="A", options={"yes": "y", "other": "o"}),
    }
    with pytest.raises(DecisionValidationError):
        validate_decision_batch(
            capabilities=GEMINI_DECISION_2_CAPABILITIES,
            nouls=nouls,
            choices=choices,
        )


def test_validate_choice_requires_other_fallback_and_respects_max_options() -> None:
    missing_other = {
        "route": ChoiceQuestion(
            instructions="Pick route",
            options={"merge": "m", "retry": "r"},
        )
    }
    with pytest.raises(DecisionValidationError):
        validate_decision_batch(capabilities=GEMINI_DECISION_2_CAPABILITIES, choices=missing_other)

    only_other = {
        "route": ChoiceQuestion(
            instructions="Pick route",
            options={"other": "o"},
        )
    }
    with pytest.raises(DecisionValidationError):
        validate_decision_batch(capabilities=GEMINI_DECISION_2_CAPABILITIES, choices=only_other)

    caps = replace(GEMINI_DECISION_2_CAPABILITIES, max_choice_options=2)
    too_many = {
        "route": ChoiceQuestion(
            instructions="Pick route",
            options={"a": "1", "b": "2", "other": "3"},
        )
    }
    with pytest.raises(DecisionValidationError):
        validate_decision_batch(capabilities=caps, choices=too_many)


def test_validate_score_respects_level_bounds() -> None:
    too_few = {"s": ScoreQuestion(instructions="Rate", levels=("only_one",))}
    with pytest.raises(DecisionValidationError):
        validate_decision_batch(capabilities=GEMINI_DECISION_2_CAPABILITIES, scores=too_few)

    caps = replace(GEMINI_DECISION_2_CAPABILITIES, max_score_levels=3)
    too_many = {"s": ScoreQuestion(instructions="Rate", levels=("l0", "l1", "l2", "l3"))}
    with pytest.raises(DecisionValidationError):
        validate_decision_batch(capabilities=caps, scores=too_many)


def test_validate_rejects_invalid_timeout() -> None:
    nouls, _, _ = _sample_batch()
    for bad in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(DecisionValidationError):
            validate_decision_batch(
                capabilities=GEMINI_DECISION_2_CAPABILITIES,
                nouls=nouls,
                timeout_sec=bad,
            )


def test_compute_hashes_are_canonical_and_sensitive_to_changes() -> None:
    nouls, choices, scores = _sample_batch()
    h1 = compute_questions_hash(nouls=nouls, choices=choices, scores=scores)

    # Reordered option keys in ChoiceQuestion must hash identically.
    choices_reordered = {
        "next_action": ChoiceQuestion(
            instructions="Pick the next workflow action.",
            options={
                "other": "None of the above.",
                "retry": "Transient test failure.",
                "merge": "All gates passed.",
            },
        )
    }
    h2 = compute_questions_hash(nouls=nouls, choices=choices_reordered, scores=scores)
    assert h1 == h2

    # Changing a criterion must change the hash.
    nouls_changed = {
        "is_green": replace(nouls["is_green"], true_criteria="exit_code == 0 only"),
    }
    h3 = compute_questions_hash(nouls=nouls_changed, choices=choices, scores=scores)
    assert h1 != h3

    # State hash is key-order independent.
    s1 = compute_state_hash({"a": 1, "b": 2})
    s2 = compute_state_hash({"b": 2, "a": 1})
    assert s1 == s2
    assert s1 != compute_state_hash({"a": 1, "b": 3})


def test_verify_lockfile_enforces_all_three_tuple_fields_ece_and_samples() -> None:
    nouls, choices, scores = _sample_batch()
    q_hash = compute_questions_hash(nouls=nouls, choices=choices, scores=scores)
    valid = CalibrationLockfile(
        route_id="merge-gate",
        question_prompt_hash=q_hash,
        model_version_id=GEMINI_DECISION_2_MODEL_ID,
        ece_measured=MAX_CALIBRATION_ECE,
        n_samples=MIN_CALIBRATION_SAMPLES,
        noul_tau_low=0.15,
        noul_tau_high=0.85,
        choice_tau_confidence=0.80,
        score_tau_confidence=0.75,
    )
    verify_lockfile(
        valid,
        route_id="merge-gate",
        question_prompt_hash=q_hash,
        model_version_id=GEMINI_DECISION_2_MODEL_ID,
    )

    # Mismatch on each of the 3 tuple fields must fail closed.
    with pytest.raises(CalibrationLockfileError):
        verify_lockfile(
            valid,
            route_id="other-route",
            question_prompt_hash=q_hash,
            model_version_id=GEMINI_DECISION_2_MODEL_ID,
        )
    with pytest.raises(CalibrationLockfileError):
        verify_lockfile(
            valid,
            route_id="merge-gate",
            question_prompt_hash="0" * 64,
            model_version_id=GEMINI_DECISION_2_MODEL_ID,
        )
    with pytest.raises(CalibrationLockfileError):
        verify_lockfile(
            valid,
            route_id="merge-gate",
            question_prompt_hash=q_hash,
            model_version_id="google/gemini-decision-3",
        )

    # ECE > 0.05 or n_samples < 100 must fail closed.
    with pytest.raises(CalibrationLockfileError):
        verify_lockfile(
            replace(valid, ece_measured=0.0501),
            route_id="merge-gate",
            question_prompt_hash=q_hash,
            model_version_id=GEMINI_DECISION_2_MODEL_ID,
        )
    with pytest.raises(CalibrationLockfileError):
        verify_lockfile(
            replace(valid, n_samples=99),
            route_id="merge-gate",
            question_prompt_hash=q_hash,
            model_version_id=GEMINI_DECISION_2_MODEL_ID,
        )

    # Invalid noul cutoff ordering must fail closed.
    with pytest.raises(CalibrationLockfileError):
        verify_lockfile(
            replace(valid, noul_tau_low=0.85, noul_tau_high=0.85),
            route_id="merge-gate",
            question_prompt_hash=q_hash,
            model_version_id=GEMINI_DECISION_2_MODEL_ID,
        )
    with pytest.raises(CalibrationLockfileError):
        verify_lockfile(
            replace(valid, noul_tau_low=0.2, noul_tau_high=None),
            route_id="merge-gate",
            question_prompt_hash=q_hash,
            model_version_id=GEMINI_DECISION_2_MODEL_ID,
        )


def test_lockfile_json_roundtrip_and_safe_filename(tmp_path: Path) -> None:
    q_hash = "a" * 64
    lockfile = CalibrationLockfile(
        route_id="triage-route",
        question_prompt_hash=q_hash,
        model_version_id=GEMINI_DECISION_2_MODEL_ID,
        ece_measured=0.023,
        n_samples=150,
        noul_tau_low=0.2,
        noul_tau_high=0.8,
        choice_tau_confidence=0.85,
        score_tau_confidence=0.7,
    )
    fname = lockfile_filename("triage-route", GEMINI_DECISION_2_MODEL_ID)
    assert fname == "calibration.triage-route.google_gemini-decision-2.json"
    out_path = write_lockfile(lockfile, tmp_path / fname)
    loaded = load_lockfile(out_path)
    assert loaded == lockfile
