"""Offline calibration helper and CLI for System One decision routes."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from legion.decisions.lockfile import (
    MIN_CALIBRATION_SAMPLES,
    lockfile_filename,
    lockfile_to_dict,
    verify_lockfile,
    write_lockfile,
)
from legion.decisions.types import (
    GEMINI_DECISION_2_SNAPSHOT_ID,
    CalibrationLockfile,
    CalibrationLockfileError,
)
from legion.domain.errors import EXIT_INVALID_INPUT, EXIT_OK, InvalidInputError, LegionError

DEFAULT_NUM_BINS = 10
DEFAULT_SWEEP_MARGINS: tuple[float, ...] = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40)


@dataclass(frozen=True)
class LabeledTrace:
    probability: float
    label: int  # 0 or 1


@dataclass(frozen=True)
class ReliabilityBin:
    bin_index: int
    lower: float
    upper: float
    count: int
    mean_probability: float
    empirical_rate: float
    gap: float


@dataclass(frozen=True)
class OperatingPoint:
    tau_low: float
    tau_high: float
    accepted: int
    rejected: int
    escalated: int
    escalation_rate: float
    precision: float | None
    false_positive_rate: float | None
    false_negative_rate: float | None
    auto_accuracy: float | None


@dataclass(frozen=True)
class CalibrationReport:
    lockfile: CalibrationLockfile
    brier_score: float
    reliability_bins: tuple[ReliabilityBin, ...]
    selected_operating_point: OperatingPoint
    operating_points: tuple[OperatingPoint, ...]


def load_labeled_traces(path: Path) -> list[LabeledTrace]:
    """Load and validate labeled JSONL traces (`probability`, `label`) requiring N >= 100."""
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise InvalidInputError(f"Failed reading calibration traces {path}: {exc}") from exc

    traces: list[LabeledTrace] = []
    for line_no, raw_line in enumerate(lines, start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            obj = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise InvalidInputError(f"Invalid JSON on line {line_no} of {path}: {exc}") from exc
        if not isinstance(obj, dict):
            raise InvalidInputError(f"Expected JSON object on line {line_no} of {path}")

        prob_raw = obj.get("probability")
        if isinstance(prob_raw, bool) or not isinstance(prob_raw, (int, float)):
            raise InvalidInputError(f"Line {line_no}: 'probability' must be a number")
        prob = float(prob_raw)
        if not math.isfinite(prob) or not (0.0 <= prob <= 1.0):
            raise InvalidInputError(f"Line {line_no}: 'probability' must be finite in [0.0, 1.0]")

        label_raw = obj.get("label")
        if isinstance(label_raw, bool):
            label = int(label_raw)
        elif isinstance(label_raw, int) and label_raw in {0, 1}:
            label = label_raw
        else:
            raise InvalidInputError(f"Line {line_no}: 'label' must be bool or 0/1")

        traces.append(LabeledTrace(probability=prob, label=label))

    if len(traces) < MIN_CALIBRATION_SAMPLES:
        raise InvalidInputError(
            f"Calibration requires at least {MIN_CALIBRATION_SAMPLES} labeled traces, got {len(traces)}"
        )
    return traces


def compute_reliability_bins(
    traces: Sequence[LabeledTrace],
    *,
    num_bins: int = DEFAULT_NUM_BINS,
) -> tuple[ReliabilityBin, ...]:
    """Compute equal-width reliability bins over [0.0, 1.0]."""
    if num_bins < 1:
        raise InvalidInputError(f"num_bins must be >= 1, got {num_bins}")
    if not traces:
        raise InvalidInputError("Cannot compute reliability bins over empty traces")

    buckets: list[list[LabeledTrace]] = [[] for _ in range(num_bins)]
    for trace in traces:
        idx = min(int(trace.probability * num_bins), num_bins - 1)
        buckets[idx].append(trace)

    bins: list[ReliabilityBin] = []
    for idx, bucket in enumerate(buckets):
        lower = idx / num_bins
        upper = (idx + 1) / num_bins
        count = len(bucket)
        if count == 0:
            mean_prob = 0.0
            emp_rate = 0.0
            gap = 0.0
        else:
            mean_prob = sum(t.probability for t in bucket) / count
            emp_rate = sum(t.label for t in bucket) / count
            gap = abs(mean_prob - emp_rate)
        bins.append(
            ReliabilityBin(
                bin_index=idx,
                lower=lower,
                upper=upper,
                count=count,
                mean_probability=mean_prob,
                empirical_rate=emp_rate,
                gap=gap,
            )
        )
    return tuple(bins)


def compute_ece(bins: Sequence[ReliabilityBin], total_samples: int) -> float:
    """Compute Expected Calibration Error (weighted mean absolute bin gap)."""
    if total_samples <= 0:
        raise InvalidInputError("total_samples must be > 0")
    return sum((b.count / total_samples) * b.gap for b in bins)


def compute_brier_score(traces: Sequence[LabeledTrace]) -> float:
    """Compute proper Brier score mean((p_i - y_i)^2)."""
    if not traces:
        raise InvalidInputError("Cannot compute Brier score over empty traces")
    return sum((t.probability - t.label) ** 2 for t in traces) / len(traces)


def evaluate_noul_operating_point(
    traces: Sequence[LabeledTrace],
    *,
    tau_low: float,
    tau_high: float,
) -> OperatingPoint:
    """Evaluate a 3-band (tau_low, tau_high) operating point on labeled binary traces."""
    n = len(traces)
    if n == 0:
        raise InvalidInputError("Cannot evaluate operating point over empty traces")

    tp = fp = tn = fn = escalated = 0
    for t in traces:
        if t.probability >= tau_high:
            if t.label == 1:
                tp += 1
            else:
                fp += 1
        elif t.probability <= tau_low:
            if t.label == 0:
                tn += 1
            else:
                fn += 1
        else:
            escalated += 1

    accepted = tp + fp
    rejected = tn + fn
    decided = accepted + rejected
    total_neg = fp + tn
    total_pos = tp + fn

    return OperatingPoint(
        tau_low=tau_low,
        tau_high=tau_high,
        accepted=accepted,
        rejected=rejected,
        escalated=escalated,
        escalation_rate=escalated / n,
        precision=(tp / accepted) if accepted > 0 else None,
        false_positive_rate=(fp / total_neg) if total_neg > 0 else None,
        false_negative_rate=(fn / total_pos) if total_pos > 0 else None,
        auto_accuracy=((tp + tn) / decided) if decided > 0 else None,
    )


def sweep_noul_operating_points(
    traces: Sequence[LabeledTrace],
    *,
    margins: Sequence[float] = DEFAULT_SWEEP_MARGINS,
) -> tuple[OperatingPoint, ...]:
    """Sweep symmetric (tau_low, 1 - tau_low) operating points for noul 3-band gating."""
    points: list[OperatingPoint] = []
    for margin in margins:
        tau_low = round(float(margin), 4)
        tau_high = round(1.0 - float(margin), 4)
        if 0.0 <= tau_low < tau_high <= 1.0:
            points.append(evaluate_noul_operating_point(traces, tau_low=tau_low, tau_high=tau_high))
    if not points:
        raise InvalidInputError("No valid (tau_low, tau_high) operating points produced by sweep")
    return tuple(points)


def select_noul_operating_point(
    points: Sequence[OperatingPoint],
    *,
    max_escalation_rate: float = 0.20,
) -> OperatingPoint:
    """Select the highest-accuracy operating point within the target escalation rate cap."""
    if not points:
        raise InvalidInputError("Cannot select operating point from empty sweep")
    eligible = [p for p in points if p.auto_accuracy is not None and p.escalation_rate <= max_escalation_rate]
    if not eligible:
        min_esc = min(p.escalation_rate for p in points)
        raise CalibrationLockfileError(
            f"No operating point satisfies max_escalation_rate={max_escalation_rate:.4f} "
            f"(minimum observed escalation_rate={min_esc:.4f})"
        )
    return max(
        eligible,
        key=lambda p: (
            p.auto_accuracy if p.auto_accuracy is not None else -1.0,
            -p.escalation_rate,
        ),
    )


def calibrate_traces(
    traces: Sequence[LabeledTrace],
    *,
    route_id: str,
    question_prompt_hash: str,
    model_version_id: str = GEMINI_DECISION_2_SNAPSHOT_ID,
    num_bins: int = DEFAULT_NUM_BINS,
    max_escalation_rate: float = 0.20,
    choice_tau_confidence: float | None = None,
    score_tau_confidence: float | None = None,
    enforce_ece_bound: bool = True,
) -> CalibrationReport:
    """Compute calibration metrics, select noul cutoffs, and verify the resulting lockfile."""
    if len(traces) < MIN_CALIBRATION_SAMPLES:
        raise InvalidInputError(
            f"Calibration requires at least {MIN_CALIBRATION_SAMPLES} labeled traces, got {len(traces)}"
        )

    bins = compute_reliability_bins(traces, num_bins=num_bins)
    ece = compute_ece(bins, len(traces))
    brier = compute_brier_score(traces)
    points = sweep_noul_operating_points(traces)
    selected = select_noul_operating_point(points, max_escalation_rate=max_escalation_rate)

    lockfile = CalibrationLockfile(
        route_id=route_id,
        question_prompt_hash=question_prompt_hash,
        model_version_id=model_version_id,
        ece_measured=ece,
        n_samples=len(traces),
        noul_tau_low=selected.tau_low,
        noul_tau_high=selected.tau_high,
        choice_tau_confidence=choice_tau_confidence,
        score_tau_confidence=score_tau_confidence,
    )
    if enforce_ece_bound:
        verify_lockfile(
            lockfile,
            route_id=route_id,
            question_prompt_hash=question_prompt_hash,
            model_version_id=model_version_id,
        )

    return CalibrationReport(
        lockfile=lockfile,
        brier_score=brier,
        reliability_bins=bins,
        selected_operating_point=selected,
        operating_points=points,
    )


def format_reliability_table(bins: Sequence[ReliabilityBin]) -> str:
    """Render a compact 10-bin ASCII reliability diagram table."""
    lines = [
        "Bin        Count   MeanProb   EmpRate   |Gap|",
        "---------------------------------------------",
    ]
    lines.extend(
        f"[{b.lower:.1f},{b.upper:.1f}]  {b.count:5d}   "
        f"{b.mean_probability:8.4f}  {b.empirical_rate:8.4f}  {b.gap:6.4f}"
        for b in bins
    )
    return "\n".join(lines)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m legion.decisions.calibrate",
        description="Compute 10-bin ECE, Brier score, reliability table, and write a calibration lockfile.",
    )
    parser.add_argument("--traces", type=Path, required=True, help="Path to JSONL labeled traces (N >= 100)")
    parser.add_argument("--route-id", type=str, required=True, help="Route identifier")
    parser.add_argument(
        "--question-prompt-hash",
        type=str,
        required=True,
        help="SHA-256 hash of canonicalized question criteria",
    )
    parser.add_argument(
        "--model-version-id",
        type=str,
        default=GEMINI_DECISION_2_SNAPSHOT_ID,
        help=f"Pinned model snapshot ID (default: {GEMINI_DECISION_2_SNAPSHOT_ID})",
    )
    parser.add_argument("--out-dir", type=Path, default=Path(), help="Directory to write lockfile JSON")
    parser.add_argument(
        "--max-escalation-rate",
        type=float,
        default=0.20,
        help="Target maximum escalation rate for operating-point selection (default: 0.20)",
    )
    parser.add_argument("--choice-tau-confidence", type=float, default=None, help="Optional choice cutoff")
    parser.add_argument("--score-tau-confidence", type=float, default=None, help="Optional score cutoff")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit machine-readable JSON")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        traces = load_labeled_traces(args.traces)
        report = calibrate_traces(
            traces,
            route_id=args.route_id,
            question_prompt_hash=args.question_prompt_hash,
            model_version_id=args.model_version_id,
            max_escalation_rate=args.max_escalation_rate,
            choice_tau_confidence=args.choice_tau_confidence,
            score_tau_confidence=args.score_tau_confidence,
            enforce_ece_bound=True,
        )
        out_path = write_lockfile(
            report.lockfile,
            args.out_dir / lockfile_filename(args.route_id, args.model_version_id),
        )
    except (LegionError, CalibrationLockfileError) as exc:
        if args.as_json:
            print(json.dumps({"error": exc.error_code, "message": str(exc)}), file=sys.stderr)
        else:
            print(f"error ({exc.error_code}): {exc}", file=sys.stderr)
        return exc.exit_code if hasattr(exc, "exit_code") else EXIT_INVALID_INPUT

    if args.as_json:
        print(
            json.dumps(
                {
                    "lockfile_path": str(out_path),
                    "lockfile": lockfile_to_dict(report.lockfile),
                    "brier_score": report.brier_score,
                    "selected_operating_point": {
                        "tau_low": report.selected_operating_point.tau_low,
                        "tau_high": report.selected_operating_point.tau_high,
                        "escalation_rate": report.selected_operating_point.escalation_rate,
                        "auto_accuracy": report.selected_operating_point.auto_accuracy,
                    },
                },
                indent=2,
            )
        )
    else:
        print(f"Wrote calibration lockfile: {out_path}")
        print(
            f"N={report.lockfile.n_samples} | ECE={report.lockfile.ece_measured:.4f} | "
            f"Brier={report.brier_score:.4f} | "
            f"tau_low={report.selected_operating_point.tau_low} | "
            f"tau_high={report.selected_operating_point.tau_high}"
        )
        print(format_reliability_table(report.reliability_bins))
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
