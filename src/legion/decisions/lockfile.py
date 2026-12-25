"""Strict calibration lockfile validation and JSON persistence."""

from __future__ import annotations

import json
import math
import os
import re
import tempfile
from collections.abc import Mapping
from pathlib import Path

from legion.decisions.types import CalibrationLockfile, CalibrationLockfileError

MAX_CALIBRATION_ECE = 0.05
MIN_CALIBRATION_SAMPLES = 100

_SAFE_SEGMENT_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _validate_unit_float(value: float, field_name: str) -> None:
    if isinstance(value, bool) or not math.isfinite(value) or not (0.0 <= value <= 1.0):
        raise CalibrationLockfileError(f"{field_name} must be a finite float in [0.0, 1.0], got {value!r}")


def verify_lockfile(
    lockfile: CalibrationLockfile,
    *,
    route_id: str,
    question_prompt_hash: str,
    model_version_id: str,
) -> None:
    """Fail-closed verification of calibration lockfile tuple, ECE, sample count, and cutoffs."""
    if not route_id.strip() or not question_prompt_hash.strip() or not model_version_id.strip():
        raise CalibrationLockfileError(
            "Expected route_id, question_prompt_hash, and model_version_id must be non-empty"
        )

    if lockfile.route_id != route_id:
        raise CalibrationLockfileError(
            f"Lockfile route_id mismatch: expected {route_id!r}, got {lockfile.route_id!r}"
        )
    if lockfile.question_prompt_hash != question_prompt_hash:
        raise CalibrationLockfileError(
            "Lockfile question_prompt_hash mismatch: "
            f"expected {question_prompt_hash!r}, got {lockfile.question_prompt_hash!r}"
        )
    if lockfile.model_version_id != model_version_id:
        raise CalibrationLockfileError(
            "Lockfile model_version_id mismatch: "
            f"expected {model_version_id!r}, got {lockfile.model_version_id!r}"
        )

    if (
        isinstance(lockfile.ece_measured, bool)
        or not math.isfinite(lockfile.ece_measured)
        or lockfile.ece_measured < 0.0
        or lockfile.ece_measured > MAX_CALIBRATION_ECE
    ):
        raise CalibrationLockfileError(
            f"Lockfile ece_measured={lockfile.ece_measured!r} violates bound [0.0, {MAX_CALIBRATION_ECE}]"
        )

    if isinstance(lockfile.n_samples, bool) or lockfile.n_samples < MIN_CALIBRATION_SAMPLES:
        raise CalibrationLockfileError(
            f"Lockfile n_samples={lockfile.n_samples!r} is below minimum {MIN_CALIBRATION_SAMPLES}"
        )

    if (lockfile.noul_tau_low is None) != (lockfile.noul_tau_high is None):
        raise CalibrationLockfileError("noul_tau_low and noul_tau_high must both be set or both be None")
    if lockfile.noul_tau_low is not None and lockfile.noul_tau_high is not None:
        _validate_unit_float(lockfile.noul_tau_low, "noul_tau_low")
        _validate_unit_float(lockfile.noul_tau_high, "noul_tau_high")
        if lockfile.noul_tau_low >= lockfile.noul_tau_high:
            raise CalibrationLockfileError(
                f"noul_tau_low ({lockfile.noul_tau_low}) must be strictly less than "
                f"noul_tau_high ({lockfile.noul_tau_high})"
            )

    if lockfile.choice_tau_confidence is not None:
        _validate_unit_float(lockfile.choice_tau_confidence, "choice_tau_confidence")

    if lockfile.score_tau_confidence is not None:
        _validate_unit_float(lockfile.score_tau_confidence, "score_tau_confidence")


def lockfile_filename(route_id: str, model_version_id: str) -> str:
    """Build a safe canonical filename `calibration.<route>.<model_version_id>.json`."""
    safe_route = _SAFE_SEGMENT_RE.sub("_", route_id.strip()).strip("._-")
    safe_model = _SAFE_SEGMENT_RE.sub("_", model_version_id.strip()).strip("._-")
    if not safe_route or not safe_model:
        raise CalibrationLockfileError("route_id and model_version_id must contain valid filename characters")
    return f"calibration.{safe_route}.{safe_model}.json"


def lockfile_to_dict(lockfile: CalibrationLockfile) -> dict[str, object]:
    """Serialize a CalibrationLockfile to a JSON-compatible dictionary."""
    return {
        "route_id": lockfile.route_id,
        "question_prompt_hash": lockfile.question_prompt_hash,
        "model_version_id": lockfile.model_version_id,
        "ece_measured": lockfile.ece_measured,
        "n_samples": lockfile.n_samples,
        "noul_tau_low": lockfile.noul_tau_low,
        "noul_tau_high": lockfile.noul_tau_high,
        "choice_tau_confidence": lockfile.choice_tau_confidence,
        "score_tau_confidence": lockfile.score_tau_confidence,
    }


def _require_str(data: Mapping[str, object], key: str) -> str:
    val = data.get(key)
    if not isinstance(val, str) or not val.strip():
        raise CalibrationLockfileError(f"Lockfile field {key!r} must be a non-empty string")
    return val


def _require_float(data: Mapping[str, object], key: str) -> float:
    val = data.get(key)
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise CalibrationLockfileError(f"Lockfile field {key!r} must be a number")
    result = float(val)
    if not math.isfinite(result):
        raise CalibrationLockfileError(f"Lockfile field {key!r} must be finite")
    return result


def _optional_float(data: Mapping[str, object], key: str) -> float | None:
    val = data.get(key)
    if val is None:
        return None
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise CalibrationLockfileError(f"Lockfile field {key!r} must be a number or null")
    result = float(val)
    if not math.isfinite(result):
        raise CalibrationLockfileError(f"Lockfile field {key!r} must be finite")
    return result


def lockfile_from_dict(data: Mapping[str, object]) -> CalibrationLockfile:
    """Parse a CalibrationLockfile from a JSON object with strict field validation."""
    n_samples_raw = data.get("n_samples")
    if isinstance(n_samples_raw, bool) or not isinstance(n_samples_raw, int):
        raise CalibrationLockfileError("Lockfile field 'n_samples' must be an integer")

    return CalibrationLockfile(
        route_id=_require_str(data, "route_id"),
        question_prompt_hash=_require_str(data, "question_prompt_hash"),
        model_version_id=_require_str(data, "model_version_id"),
        ece_measured=_require_float(data, "ece_measured"),
        n_samples=n_samples_raw,
        noul_tau_low=_optional_float(data, "noul_tau_low"),
        noul_tau_high=_optional_float(data, "noul_tau_high"),
        choice_tau_confidence=_optional_float(data, "choice_tau_confidence"),
        score_tau_confidence=_optional_float(data, "score_tau_confidence"),
    )


def write_lockfile(lockfile: CalibrationLockfile, path: Path) -> Path:
    """Atomically write a CalibrationLockfile as canonical indented JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(lockfile_to_dict(lockfile), indent=2, sort_keys=True) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=".cal-", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        tmp_path.replace(path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return path


def load_lockfile(path: Path) -> CalibrationLockfile:
    """Load and parse a CalibrationLockfile from disk."""
    try:
        raw = path.read_text(encoding="utf-8")
        parsed = json.loads(raw)
    except (OSError, json.JSONDecodeError) as exc:
        raise CalibrationLockfileError(f"Failed loading calibration lockfile {path}: {exc}") from exc
    if not isinstance(parsed, dict):
        raise CalibrationLockfileError(f"Calibration lockfile {path} must contain a JSON object")
    return lockfile_from_dict(parsed)
