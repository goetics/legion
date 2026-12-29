"""Deterministic worker failure classifier, redacted signatures, and failures.jsonl telemetry."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

from legion.domain.models import SCHEMA_VERSION, format_utc


class FailureClass(StrEnum):
    RATE_LIMIT_429 = "RATE_LIMIT_429"
    MAX_TURNS = "MAX_TURNS"
    INVALID_FLAG = "INVALID_FLAG"
    PROTECTED_PATH_ABORT = "PROTECTED_PATH_ABORT"
    SANDBOX_DENIED = "SANDBOX_DENIED"
    MODEL_NOT_ENTITLED = "MODEL_NOT_ENTITLED"
    REFUSAL = "REFUSAL"
    POLICY_REJECTED = "POLICY_REJECTED"
    QUOTA_EXHAUSTED = "QUOTA_EXHAUSTED"
    TIMEOUT = "TIMEOUT"
    POLICY_VIOLATION = "POLICY_VIOLATION"
    SPAWN_ERROR = "SPAWN_ERROR"
    UNKNOWN = "UNKNOWN"


@dataclass(frozen=True)
class FailureDiagnostic:
    provider: str
    model: str
    mode: str
    failure_class: FailureClass
    normalized_detail: str
    signature: str
    exit_code: int | None = None

    def to_record(
        self,
        *,
        event_id: str,
        recorded_at_utc: datetime,
        campaign_id: str | None = None,
        task_id: str | None = None,
    ) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "event": "failure",
            "event_id": event_id,
            "recorded_at_utc": format_utc(recorded_at_utc),
            "campaign_id": campaign_id,
            "task_id": task_id,
            "provider": self.provider,
            "model": self.model,
            "mode": self.mode,
            "failure_class": self.failure_class.value,
            "normalized_detail": self.normalized_detail,
            "signature": self.signature,
            "exit_code": self.exit_code,
        }


_REDACT_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(?:/home|/Users)/[A-Za-z0-9._-]+"), "<HOME>"),
    (re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]{8,}"), "Bearer <REDACTED>"),
    (re.compile(r"(?i)\b(?:api[_-]?key|token|secret|password)\s*[=:]\s*[^\s,;\"']+"), "<REDACTED_ASSIGN>"),
    (re.compile(r"\bsk-[A-Za-z0-9_-]{12,}\b"), "<REDACTED_KEY>"),
    (re.compile(r"\bAIza[0-9A-Za-z_-]{20,}\b"), "<REDACTED_KEY>"),
    (
        re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", re.IGNORECASE),
        "<UUID>",
    ),
)


def redact_diagnostic_text(raw: str, max_len: int = 200) -> str:
    cleaned = " ".join(raw.split())
    for pat, repl in _REDACT_PATTERNS:
        cleaned = pat.sub(repl, cleaned)
    return cleaned[:max_len]


def _make_signature(provider: str, model: str, mode: str, fclass: FailureClass, key: str) -> str:
    payload = f"{provider}|{model}|{mode}|{fclass.value}|{key}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def classify_worker_failure(
    *,
    provider: str,
    model: str,
    mode: str,
    exit_code: int | None,
    timed_out: bool,
    spawn_error: str | None,
    stdout_text: str,
    stderr_text: str,
    policy_violation: bool = False,
) -> FailureDiagnostic | None:
    """Deterministically classify a non-zero/failed worker run without leaking secrets."""
    if not timed_out and spawn_error is None and exit_code == 0 and not policy_violation:
        return None

    combined = f"{stderr_text}\n{stdout_text}"
    lower = combined.lower()

    if spawn_error is not None:
        detail = redact_diagnostic_text(spawn_error)
        return FailureDiagnostic(
            provider,
            model,
            mode,
            FailureClass.SPAWN_ERROR,
            detail,
            _make_signature(provider, model, mode, FailureClass.SPAWN_ERROR, "spawn"),
            exit_code,
        )
    if timed_out:
        return FailureDiagnostic(
            provider,
            model,
            mode,
            FailureClass.TIMEOUT,
            "worker execution timed out",
            _make_signature(provider, model, mode, FailureClass.TIMEOUT, "timeout"),
            exit_code,
        )
    if policy_violation:
        return FailureDiagnostic(
            provider,
            model,
            mode,
            FailureClass.POLICY_VIOLATION,
            "worktree scope or locked-test violation",
            _make_signature(provider, model, mode, FailureClass.POLICY_VIOLATION, "worktree_policy"),
            exit_code,
        )

    if re.search(r"(?im)^\s*(?:error:\s*)?HTTP(?:/[0-9.]+)?\s+429\b", stderr_text):
        return FailureDiagnostic(
            provider,
            model,
            mode,
            FailureClass.RATE_LIMIT_429,
            "HTTP 429 rate limit",
            _make_signature(provider, model, mode, FailureClass.RATE_LIMIT_429, "429"),
            exit_code,
        )
    if "error_max_turns" in lower or "maxturns" in lower or "max turns" in lower:
        return FailureDiagnostic(
            provider,
            model,
            mode,
            FailureClass.MAX_TURNS,
            "reached autonomous max turns limit",
            _make_signature(provider, model, mode, FailureClass.MAX_TURNS, "max_turns"),
            exit_code,
        )
    if ".git/head" in lower or (".git/" in lower and "protected" in lower):
        return FailureDiagnostic(
            provider,
            model,
            mode,
            FailureClass.PROTECTED_PATH_ABORT,
            "aborted on protected .git/* read",
            _make_signature(provider, model, mode, FailureClass.PROTECTED_PATH_ABORT, "git_protected"),
            exit_code,
        )
    if ("--effort" in lower or "unknown option" in lower or "unrecognized arguments" in lower) and (
        "reject" in lower
        or "invalid" in lower
        or "unsupported" in lower
        or "unknown" in lower
        or "unrecognized" in lower
    ):
        flag_key = "effort" if "--effort" in lower else "cli_flag"
        return FailureDiagnostic(
            provider,
            model,
            mode,
            FailureClass.INVALID_FLAG,
            redact_diagnostic_text(combined, 140),
            _make_signature(provider, model, mode, FailureClass.INVALID_FLAG, flag_key),
            exit_code,
        )
    if ("bash" in lower and ("denied" in lower or "disallowed" in lower or "not allowed" in lower)) or (
        "sandbox" in lower and "failifunavailable" in lower
    ):
        return FailureDiagnostic(
            provider,
            model,
            mode,
            FailureClass.SANDBOX_DENIED,
            "shell/bash execution denied in headless sandbox",
            _make_signature(provider, model, mode, FailureClass.SANDBOX_DENIED, "bash_denied"),
            exit_code,
        )
    if "not entitled" in lower or "model_not_found" in lower or "does not have access to model" in lower:
        return FailureDiagnostic(
            provider,
            model,
            mode,
            FailureClass.MODEL_NOT_ENTITLED,
            "model not entitled on active subscription",
            _make_signature(provider, model, mode, FailureClass.MODEL_NOT_ENTITLED, "entitlement"),
            exit_code,
        )
    if "resource_exhausted" in lower or "quota exceeded" in lower or "insufficient_quota" in lower:
        return FailureDiagnostic(
            provider,
            model,
            mode,
            FailureClass.QUOTA_EXHAUSTED,
            "provider quota exhausted",
            _make_signature(provider, model, mode, FailureClass.QUOTA_EXHAUSTED, "quota"),
            exit_code,
        )
    if "i cannot assist" in lower or "content policy" in lower or "safety refusal" in lower:
        return FailureDiagnostic(
            provider,
            model,
            mode,
            FailureClass.REFUSAL,
            "model task refusal",
            _make_signature(provider, model, mode, FailureClass.REFUSAL, "refusal"),
            exit_code,
        )

    return FailureDiagnostic(
        provider,
        model,
        mode,
        FailureClass.UNKNOWN,
        redact_diagnostic_text(combined, 140) or f"exited with code {exit_code}",
        _make_signature(provider, model, mode, FailureClass.UNKNOWN, f"exit_{exit_code}"),
        exit_code,
    )


def append_failure_event(state_dir: Path, record: dict[str, Any]) -> Path:
    path = state_dir / "telemetry" / "failures.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, sort_keys=True) + "\n")
    return path


def load_failure_events(state_dir: Path) -> list[dict[str, Any]]:
    path = state_dir / "telemetry" / "failures.jsonl"
    if not path.is_file():
        return []
    events: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            events.append(obj)
    return events
