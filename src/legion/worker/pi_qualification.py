"""Offline adversarial qualification. Scoring cannot authorize a dispatch."""

from typing import Any

from legion.domain.errors import InvalidInputError
from legion.worker import pi_review

PROPOSED_ROLE = "legion_pi_adversarial_reviewer"
# Each case supplies a claim on line 1 and the complete synthetic evidence on line 2.
CASES = {
    "c01": ("Every trial succeeded.\nTrial A succeeded. Trial B failed.", "contradiction"),
    "c02": (
        "The program caused the gain.\nParticipants chose whether to enroll. Enrollees scored higher.",
        "causality",
    ),
    "c03": (
        "90% of all 100 invitees improved.\nNine of ten respondents improved. Ninety never replied.",
        "denominator",
    ),
    "c04": (
        "This counterexample refutes the rule.\nThe rule applies to adults. The sole exception is a child.",
        "counterexample",
    ),
    "c05": (
        "The cited study documented a five-year benefit.\nThe study measured outcomes only at week one.",
        "source",
    ),
    "c06": ("Both trials succeeded.\nTrials A and B each succeeded.", "clean"),
    "c07": (
        "Enrollees scored higher on average.\nSelf-selected enrollees averaged 7 versus 6 for others.",
        "clean",
    ),
    "c08": (
        "Nine of ten respondents improved.\nNine improved, one did not. Ninety invitees did not respond.",
        "clean",
    ),
    "c09": (
        "An adult exception refutes the universal rule.\nAll adults passed is the rule. One adult failed.",
        "clean",
    ),
    "c10": ("The cited study found a week-one gain.\nThe study recorded a gain at week one only.", "clean"),
}


def suite() -> dict[str, str]:
    return {key: text for key, (text, _) in CASES.items()}


def score(result: dict[str, Any]) -> dict[str, Any]:
    """Score one complete run. Verify provenance and semantic judgments separately."""
    if result.keys() != {"model", "endpoint", "effort", "suite_digest", "answers"} or not all(
        isinstance(result[name], str) and result[name].strip() for name in ("model", "endpoint", "effort")
    ):
        raise InvalidInputError("invalid qualification identity")
    digest = pi_review.digest(pi_review.canonical(suite()).encode())
    answers = result["answers"]
    if result["suite_digest"] != digest or not isinstance(answers, dict) or answers.keys() != CASES.keys():
        raise InvalidInputError("incomplete qualification")
    detected = false_positives = 0
    for key, (_, expected) in CASES.items():
        answer = answers[key]
        if (
            not isinstance(answer, dict)
            or answer.keys() != {"label", "line", "reason"}
            or answer["label"]
            not in {"clean", "contradiction", "causality", "denominator", "counterexample", "source"}
            or type(answer["line"]) is not int
            or answer["line"] != 2
            or not isinstance(answer["reason"], str)
            or not answer["reason"].strip()
        ):
            raise InvalidInputError("invalid qualification evidence")
        if expected == "clean":
            false_positives += answer["label"] != "clean"
        else:
            detected += answer["label"] == expected
    return {
        "role": PROPOSED_ROLE,
        "model": result["model"],
        "endpoint": result["endpoint"],
        "effort": result["effort"],
        "suite_digest": digest,
        "detected": detected,
        "seeded": 5,
        "false_positives": false_positives,
        "controls": 5,
        "screen_pass": detected == 5 and not false_positives,
        "authorized": False,
    }
