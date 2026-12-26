from __future__ import annotations

import json
from pathlib import Path

import pytest

from legion.decisions.calibrate import (
    LabeledTrace,
    calibrate_traces,
    compute_brier_score,
    compute_ece,
    compute_reliability_bins,
    format_reliability_table,
    load_labeled_traces,
    main,
    sweep_noul_operating_points,
)
from legion.decisions.lockfile import load_lockfile, verify_lockfile
from legion.decisions.types import GEMINI_DECISION_2_SNAPSHOT_ID, CalibrationLockfileError
from legion.domain.errors import EXIT_INVALID_INPUT, EXIT_OK, InvalidInputError


def _make_calibrated_traces(repeats: int = 1) -> list[LabeledTrace]:
    """Build 100 * repeats well-calibrated traces (exact bin rates match predicted probabilities -> ECE == 0)."""
    traces: list[LabeledTrace] = []
    # 5 probability buckets of 20 samples each: 0.05 (1/20), 0.15 (3/20), 0.50 (10/20), 0.85 (17/20), 0.95 (19/20)
    buckets = [(0.05, 1), (0.15, 3), (0.50, 10), (0.85, 17), (0.95, 19)]
    for _ in range(repeats):
        for prob, positives in buckets:
            traces.extend(LabeledTrace(probability=prob, label=1 if i < positives else 0) for i in range(20))
    return traces


def _write_traces_jsonl(path: Path, traces: list[LabeledTrace]) -> Path:
    lines = [json.dumps({"probability": t.probability, "label": t.label}) for t in traces]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_load_labeled_traces_rejects_fewer_than_100_samples(tmp_path: Path) -> None:
    path = _write_traces_jsonl(tmp_path / "small.jsonl", _make_calibrated_traces()[:99])
    with pytest.raises(InvalidInputError):
        load_labeled_traces(path)


def test_calibration_metrics_and_ece_bound() -> None:
    traces = _make_calibrated_traces()
    assert len(traces) == 100
    bins = compute_reliability_bins(traces, num_bins=10)
    assert len(bins) == 10
    ece = compute_ece(bins, len(traces))
    assert ece == pytest.approx(0.0, abs=1e-9)

    brier = compute_brier_score(traces)
    assert 0.0 < brier < 0.15

    points = sweep_noul_operating_points(traces)
    assert len(points) >= 4
    table = format_reliability_table(bins)
    assert "MeanProb" in table

    # Miscalibrated traces (always predicting 0.95 with 50% positive rate -> ECE == 0.45) must fail closed.
    bad_traces = [LabeledTrace(probability=0.95, label=i % 2) for i in range(100)]
    with pytest.raises(CalibrationLockfileError):
        calibrate_traces(
            bad_traces,
            route_id="bad-route",
            question_prompt_hash="b" * 64,
            enforce_ece_bound=True,
        )


def test_calibrate_cli_writes_verified_lockfile(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    traces_path = _write_traces_jsonl(tmp_path / "traces.jsonl", _make_calibrated_traces(repeats=2))
    out_dir = tmp_path / "lockfiles"
    q_hash = "c" * 64

    exit_code = main(
        [
            "--traces",
            str(traces_path),
            "--route-id",
            "merge-gate",
            "--question-prompt-hash",
            q_hash,
            "--model-version-id",
            GEMINI_DECISION_2_SNAPSHOT_ID,
            "--out-dir",
            str(out_dir),
            "--choice-tau-confidence",
            "0.85",
            "--score-tau-confidence",
            "0.75",
            "--json",
        ]
    )
    assert exit_code == EXIT_OK
    payload = json.loads(capsys.readouterr().out)
    written_path = Path(payload["lockfile_path"])
    assert written_path.name == "calibration.merge-gate.google_gemini-decision-2-20261215.json"
    assert written_path.exists()

    loaded = load_lockfile(written_path)
    verify_lockfile(
        loaded,
        route_id="merge-gate",
        question_prompt_hash=q_hash,
        model_version_id=GEMINI_DECISION_2_SNAPSHOT_ID,
    )
    assert loaded.n_samples == 200
    assert loaded.ece_measured == pytest.approx(0.0, abs=1e-6)
    assert loaded.choice_tau_confidence == pytest.approx(0.85)
    assert loaded.score_tau_confidence == pytest.approx(0.75)


def test_calibrate_cli_returns_nonzero_on_miscalibrated_traces(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bad_traces = [LabeledTrace(probability=0.95, label=i % 2) for i in range(100)]
    traces_path = _write_traces_jsonl(tmp_path / "bad.jsonl", bad_traces)
    code = main(
        [
            "--traces",
            str(traces_path),
            "--route-id",
            "bad-route",
            "--question-prompt-hash",
            "d" * 64,
            "--out-dir",
            str(tmp_path),
            "--json",
        ]
    )
    assert code == EXIT_INVALID_INPUT
    err_payload = json.loads(capsys.readouterr().err)
    assert err_payload["error"] == "CALIBRATION_LOCKFILE_ERROR"


def test_calibration_preserves_full_ece_precision_and_enforces_escalation_cap() -> None:
    # 100 predictions at 0.5500004 with 50% positive rate -> ECE = 0.0500004 > 0.05 must NOT round down.
    borderline = [LabeledTrace(probability=0.5500004, label=i % 2) for i in range(100)]
    with pytest.raises(CalibrationLockfileError):
        calibrate_traces(
            borderline,
            route_id="borderline-route",
            question_prompt_hash="e" * 64,
            max_escalation_rate=1.0,
            enforce_ece_bound=True,
        )

    # 100 balanced predictions at 0.5 -> 100% escalation across all sweep margins; 20% cap must fail closed.
    all_mid = [LabeledTrace(probability=0.5, label=i % 2) for i in range(100)]
    with pytest.raises(CalibrationLockfileError):
        calibrate_traces(
            all_mid,
            route_id="mid-route",
            question_prompt_hash="f" * 64,
            max_escalation_rate=0.20,
            enforce_ece_bound=True,
        )
