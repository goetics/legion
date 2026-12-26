"""CLI helper routines for `legion decide` and `legion calibrate`."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from legion.decisions.gates import (
    evaluate_choice_gate,
    evaluate_noul_gate,
    evaluate_score_gate,
)
from legion.decisions.google_direct import FailoverDecisionClient
from legion.decisions.lockfile import load_lockfile, verify_lockfile
from legion.decisions.openrouter import DecisionTransport
from legion.decisions.types import (
    ChoiceQuestion,
    DecisionValidationError,
    NoulQuestion,
    ScoreQuestion,
    compute_questions_hash,
)
from legion.domain.errors import InvalidInputError
from legion.domain.models import SCHEMA_VERSION, Sensitivity


@dataclass(frozen=True)
class LoadedQuestionBatch:
    nouls: dict[str, NoulQuestion]
    choices: dict[str, ChoiceQuestion]
    scores: dict[str, ScoreQuestion]
    question_prompt_hash: str


def load_questions_file(path: Path) -> LoadedQuestionBatch:
    """Load and validate a JSON question spec file containing nouls/choices/scores."""
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise InvalidInputError(f"Failed loading questions file {path}: {exc}") from exc
    if not isinstance(parsed, dict):
        raise InvalidInputError(f"Questions file {path} must contain a JSON object")

    allowed_top = {"nouls", "choices", "scores"}
    unknown_top = set(parsed.keys()) - allowed_top
    if unknown_top:
        raise DecisionValidationError(
            f"Questions file {path} contains unexpected keys: {sorted(unknown_top)!r}"
        )

    nouls: dict[str, NoulQuestion] = {}
    raw_nouls = parsed.get("nouls", {})
    if not isinstance(raw_nouls, dict):
        raise DecisionValidationError("'nouls' must be a JSON object")
    for q_id, item in raw_nouls.items():
        if not isinstance(q_id, str) or not isinstance(item, dict):
            raise DecisionValidationError(f"Noul entry {q_id!r} must be a JSON object")
        instructions = item.get("instructions")
        true_criteria = item.get("true_criteria")
        false_criteria = item.get("false_criteria")
        if not isinstance(instructions, str) or not isinstance(true_criteria, str):
            raise DecisionValidationError(f"Noul {q_id!r} requires string 'instructions' and 'true_criteria'")
        if false_criteria is not None and not isinstance(false_criteria, str):
            raise DecisionValidationError(f"Noul {q_id!r} 'false_criteria' must be a string or null")
        nouls[q_id] = NoulQuestion(
            instructions=instructions,
            true_criteria=true_criteria,
            false_criteria=false_criteria,
        )

    choices: dict[str, ChoiceQuestion] = {}
    raw_choices = parsed.get("choices", {})
    if not isinstance(raw_choices, dict):
        raise DecisionValidationError("'choices' must be a JSON object")
    for q_id, item in raw_choices.items():
        if not isinstance(q_id, str) or not isinstance(item, dict):
            raise DecisionValidationError(f"Choice entry {q_id!r} must be a JSON object")
        instructions = item.get("instructions")
        options_raw = item.get("options")
        if not isinstance(instructions, str) or not isinstance(options_raw, dict):
            raise DecisionValidationError(
                f"Choice {q_id!r} requires string 'instructions' and object 'options'"
            )
        options: dict[str, str] = {}
        for opt_k, opt_v in options_raw.items():
            if not isinstance(opt_k, str) or not isinstance(opt_v, str):
                raise DecisionValidationError(f"Choice {q_id!r} options must map strings to strings")
            options[opt_k] = opt_v
        choices[q_id] = ChoiceQuestion(instructions=instructions, options=options)

    scores: dict[str, ScoreQuestion] = {}
    raw_scores = parsed.get("scores", {})
    if not isinstance(raw_scores, dict):
        raise DecisionValidationError("'scores' must be a JSON object")
    for q_id, item in raw_scores.items():
        if not isinstance(q_id, str) or not isinstance(item, dict):
            raise DecisionValidationError(f"Score entry {q_id!r} must be a JSON object")
        instructions = item.get("instructions")
        levels_raw = item.get("levels")
        if not isinstance(instructions, str) or not isinstance(levels_raw, list):
            raise DecisionValidationError(f"Score {q_id!r} requires string 'instructions' and array 'levels'")
        levels: list[str] = []
        for level in levels_raw:
            if not isinstance(level, str):
                raise DecisionValidationError(f"Score {q_id!r} levels must be strings")
            levels.append(level)
        scores[q_id] = ScoreQuestion(instructions=instructions, levels=tuple(levels))

    q_hash = compute_questions_hash(nouls=nouls, choices=choices, scores=scores)
    return LoadedQuestionBatch(
        nouls=nouls,
        choices=choices,
        scores=scores,
        question_prompt_hash=q_hash,
    )


def load_state_input(
    *,
    state_file: Path | None,
    state_json: str | None,
) -> str | dict[str, object]:
    """Load decision state from a file (JSON object or plain text) or inline JSON string."""
    if state_json is not None:
        try:
            parsed = json.loads(state_json)
        except json.JSONDecodeError as exc:
            raise InvalidInputError(f"Invalid --state-json payload: {exc}") from exc
        if isinstance(parsed, (str, dict)):
            return parsed
        raise InvalidInputError("--state-json must decode to a JSON object or string")

    if state_file is None:
        raise InvalidInputError("Provide either --state <file> or --state-json <json>")

    try:
        raw = state_file.read_text(encoding="utf-8")
    except OSError as exc:
        raise InvalidInputError(f"Failed reading state file {state_file}: {exc}") from exc

    stripped = raw.strip()
    if stripped.startswith("{"):
        try:
            parsed_file = json.loads(stripped)
        except json.JSONDecodeError:
            return raw
        if isinstance(parsed_file, dict):
            return parsed_file
    return raw


def execute_decide_command(
    *,
    route_id: str,
    questions_path: Path,
    state_file: Path | None,
    state_json: str | None,
    lockfile_path: Path | None,
    raw_mode: bool,
    sensitivity: Sensitivity,
    timeout_sec: float,
    telemetry_path: Path,
    transport: DecisionTransport | None = None,
) -> dict[str, Any]:
    """Execute a System One decision batch with sensitivity, lockfile, and gate enforcement."""
    batch = load_questions_file(questions_path)
    state = load_state_input(state_file=state_file, state_json=state_json)

    client = FailoverDecisionClient(
        sensitivity=sensitivity,
        route_id=route_id,
        transport=transport,
        telemetry_path=telemetry_path,
    )

    lockfile = None
    if not raw_mode:
        if lockfile_path is None:
            raise InvalidInputError("Either --lockfile <path> or --raw is required")
        lockfile = load_lockfile(lockfile_path)
        verify_lockfile(
            lockfile,
            route_id=route_id,
            question_prompt_hash=batch.question_prompt_hash,
            model_version_id=client.capabilities.model_version_id,
        )

    response = client.evaluate(
        state=state,
        nouls=batch.nouls,
        choices=batch.choices,
        scores=batch.scores,
        timeout_sec=timeout_sec,
        sensitivity=sensitivity,
        route_id=route_id,
    )

    gates_payload: dict[str, Any] | None = None
    if lockfile is not None:
        gates_payload = {"nouls": {}, "choices": {}, "scores": {}}
        for q_id, noul_res in response.nouls.items():
            n_dec = evaluate_noul_gate(
                noul_res,
                lockfile,
                route_id=route_id,
                question_prompt_hash=batch.question_prompt_hash,
                model_version_id=response.model_version_id,
            )
            gates_payload["nouls"][q_id] = {
                "outcome": n_dec.outcome.value,
                "probability": n_dec.probability,
                "tau_low": n_dec.tau_low,
                "tau_high": n_dec.tau_high,
            }
        for q_id, choice_res in response.choices.items():
            allowlist = {opt: opt for opt in batch.choices[q_id].options if opt != "other"}
            c_dec = evaluate_choice_gate(
                choice_res,
                lockfile,
                route_id=route_id,
                question_prompt_hash=batch.question_prompt_hash,
                model_version_id=response.model_version_id,
                allowed_handlers=allowlist,
            )
            gates_payload["choices"][q_id] = {
                "outcome": c_dec.outcome.value,
                "choice": c_dec.choice,
                "handler": c_dec.handler,
                "confidence": c_dec.confidence,
                "tau_confidence": c_dec.tau_confidence,
            }
        for q_id, score_res in response.scores.items():
            s_dec = evaluate_score_gate(
                score_res,
                lockfile,
                route_id=route_id,
                question_prompt_hash=batch.question_prompt_hash,
                model_version_id=response.model_version_id,
            )
            gates_payload["scores"][q_id] = {
                "outcome": s_dec.outcome.value,
                "expected_score": s_dec.expected_score,
                "confidence": s_dec.confidence,
                "tau_confidence": s_dec.tau_confidence,
            }

    return {
        "schema_version": SCHEMA_VERSION,
        "route_id": route_id,
        "question_prompt_hash": batch.question_prompt_hash,
        "model_version_id": response.model_version_id,
        "provider_surface": response.provider_surface,
        "failover_reason": response.failover_reason,
        "input_tokens": response.input_tokens,
        "calibrated": lockfile is not None,
        "nouls": {
            q_id: {
                "probability": r.probability,
                "derived_confidence": r.derived_confidence,
                "provider_confidence": r.provider_confidence,
            }
            for q_id, r in response.nouls.items()
        },
        "choices": {
            q_id: {
                "choice": r.choice,
                "probabilities": dict(r.probabilities),
                "confidence": r.confidence,
            }
            for q_id, r in response.choices.items()
        },
        "scores": {
            q_id: {
                "expected_score": r.expected_score,
                "probabilities": list(r.probabilities),
                "confidence": r.confidence,
            }
            for q_id, r in response.scores.items()
        },
        "gates": gates_payload,
    }
