"""Human-confirmed sensitivity reclassification and scope-bound exceptional egress ceremonies."""

from __future__ import annotations

import getpass
import hashlib
import json
import os
import sys
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from legion.domain.errors import InvalidInputError
from legion.domain.models import Clock, Sensitivity, SystemClock, format_utc, parse_utc

_SENSITIVITY_RANK: dict[Sensitivity, int] = {
    Sensitivity.NONSENSITIVE: 0,
    Sensitivity.IN_HOUSE: 1,
    Sensitivity.LOCAL_ONLY: 2,
}


def compute_scope_hash(paths: Sequence[Path]) -> str:
    """Compute a deterministic SHA-256 digest over reviewed files or directory manifests (never logs content)."""
    hasher = hashlib.sha256()
    for p in sorted(paths, key=str):
        resolved = p.resolve()
        if not resolved.exists():
            raise InvalidInputError(f"Reviewed scope path does not exist: {p}")
        if resolved.is_file():
            hasher.update(b"F\0")
            hasher.update(str(resolved).encode("utf-8"))
            hasher.update(b"\0")
            hasher.update(resolved.read_bytes())
            hasher.update(b"\0")
        elif resolved.is_dir():
            hasher.update(b"D\0")
            hasher.update(str(resolved).encode("utf-8"))
            hasher.update(b"\0")
            for child in sorted(resolved.rglob("*")):
                if child.is_file():
                    rel = child.relative_to(resolved).as_posix()
                    hasher.update(rel.encode("utf-8"))
                    hasher.update(b"\0")
                    hasher.update(child.read_bytes())
                    hasher.update(b"\0")
        else:
            raise InvalidInputError(f"Unsupported scope path type: {p}")
    return "sha256:" + hasher.hexdigest()


def _reject_autonomous_worker() -> None:
    worker_markers = ("LEGION_WORKER_ACTIVE", "GEMINI_CODEX_WORKER", "LEGION_AGY_WORKER")
    if any(os.environ.get(m) == "1" for m in worker_markers):
        raise InvalidInputError("Autonomous workers cannot perform human sensitivity or egress authorization")


def _require_human_tty_confirmation(
    *,
    prompt_summary: str,
    expected_phrase: str,
) -> None:
    """Reject autonomous workers and non-TTY callers; require an interactively typed confirmation phrase.

    There is deliberately no programmatic confirmation hook: a caller-supplied string or callback is
    not evidence of human authorization.
    """
    _reject_autonomous_worker()
    if not (sys.stdin.isatty() and sys.stderr.isatty()):
        raise InvalidInputError(
            "Human authorization requires an interactive TTY (non-interactive/agent execution refused)"
        )
    print(prompt_summary, file=sys.stderr)
    typed = input(f"Type {expected_phrase!r} to confirm: ").strip()
    if typed != expected_phrase:
        raise InvalidInputError(f"Authorization aborted: expected confirmation phrase {expected_phrase!r}")


@dataclass(frozen=True)
class ReclassificationRecord:
    auth_id: str
    campaign_id: str
    previous_sensitivity: Sensitivity
    new_sensitivity: Sensitivity
    scope: tuple[str, ...]
    scope_hash: str
    reason: str
    actor: str
    recorded_at_utc: datetime

    def to_dict(self) -> dict[str, Any]:
        return {
            "event": "sensitivity_reclassification",
            "auth_id": self.auth_id,
            "campaign_id": self.campaign_id,
            "previous_sensitivity": self.previous_sensitivity.value,
            "new_sensitivity": self.new_sensitivity.value,
            "scope": list(self.scope),
            "scope_hash": self.scope_hash,
            "reason": self.reason,
            "actor": self.actor,
            "recorded_at_utc": format_utc(self.recorded_at_utc),
        }


@dataclass(frozen=True)
class EgressAuthorizationRecord:
    auth_id: str
    task_id: str
    deployment_id: str
    destination_provider: str
    original_sensitivity: Sensitivity
    scope: tuple[str, ...]
    scope_hash: str
    reason: str
    actor: str
    created_at_utc: datetime
    expires_at_utc: datetime
    revoked: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "event": "egress_authorization",
            "auth_id": self.auth_id,
            "task_id": self.task_id,
            "deployment_id": self.deployment_id,
            "destination_provider": self.destination_provider,
            "original_sensitivity": self.original_sensitivity.value,
            "scope": list(self.scope),
            "scope_hash": self.scope_hash,
            "reason": self.reason,
            "actor": self.actor,
            "created_at_utc": format_utc(self.created_at_utc),
            "expires_at_utc": format_utc(self.expires_at_utc),
            "revoked": self.revoked,
        }


def _append_audit_record(state_dir: Path, payload: dict[str, Any]) -> Path:
    audit_path = state_dir / "telemetry" / "authorizations.jsonl"
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    with audit_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(payload, sort_keys=True) + "\n")
    return audit_path


def reclassify_sensitivity(
    *,
    state_dir: Path,
    campaign_id: str,
    previous: Sensitivity,
    target: Sensitivity,
    reason: str,
    scope_paths: Sequence[Path] = (),
    clock: Clock | None = None,
) -> ReclassificationRecord:
    """Record a sensitivity reclassification; downgrades require interactive human confirmation.

    ``previous`` must be the authoritative stored classification (supplied by LegionService), never a
    caller assertion.
    """
    _reject_autonomous_worker()
    if not campaign_id.strip():
        raise InvalidInputError("campaign_id must be non-empty")
    if not reason.strip():
        raise InvalidInputError("reason must be non-empty")

    is_downgrade = _SENSITIVITY_RANK[target] < _SENSITIVITY_RANK[previous]
    scope_strs = tuple(str(p) for p in scope_paths)
    scope_hash = compute_scope_hash(scope_paths) if scope_paths else "sha256:empty"
    if is_downgrade:
        if not scope_paths:
            raise InvalidInputError("A sensitivity downgrade requires explicit reviewed --scope paths")
        summary = (
            f"SENSITIVITY DOWNGRADE: campaign={campaign_id} "
            f"{previous.value} -> {target.value} | scope={list(scope_strs)} | reason={reason}"
        )
        _require_human_tty_confirmation(
            prompt_summary=summary,
            expected_phrase=f"RECLASSIFY {campaign_id} TO {target.value}",
        )

    now = (clock or SystemClock()).now_utc()
    rec = ReclassificationRecord(
        auth_id=f"reclass_{uuid.uuid4().hex[:12]}",
        campaign_id=campaign_id,
        previous_sensitivity=previous,
        new_sensitivity=target,
        scope=scope_strs,
        scope_hash=scope_hash,
        reason=reason.strip(),
        actor=getpass.getuser(),
        recorded_at_utc=now,
    )
    _append_audit_record(state_dir, rec.to_dict())
    return rec


def authorize_exceptional_egress(
    *,
    state_dir: Path,
    task_id: str,
    deployment_id: str,
    destination_provider: str,
    original_sensitivity: Sensitivity,
    scope_paths: Sequence[Path],
    reason: str,
    ttl_sec: int = 1800,
    clock: Clock | None = None,
) -> EgressAuthorizationRecord:
    _reject_autonomous_worker()
    if not task_id.strip() or not deployment_id.strip() or not reason.strip():
        raise InvalidInputError("task_id, deployment_id, and reason must be non-empty")
    if not scope_paths:
        raise InvalidInputError("Exceptional egress authorization requires explicit reviewed scope_paths")
    if ttl_sec <= 0 or ttl_sec > 86_400:
        raise InvalidInputError("ttl_sec must be in [1, 86400]")

    scope_strs = tuple(str(p) for p in scope_paths)
    scope_hash = compute_scope_hash(scope_paths)
    summary = (
        f"EXCEPTIONAL EGRESS: task={task_id} destination={deployment_id} ({destination_provider}) "
        f"sensitivity={original_sensitivity.value} ttl={ttl_sec}s scope_hash={scope_hash}"
    )
    _require_human_tty_confirmation(
        prompt_summary=summary,
        expected_phrase=f"AUTHORIZE EGRESS {task_id} TO {deployment_id}",
    )

    now = (clock or SystemClock()).now_utc()
    rec = EgressAuthorizationRecord(
        auth_id=f"egress_{uuid.uuid4().hex[:12]}",
        task_id=task_id,
        deployment_id=deployment_id,
        destination_provider=destination_provider,
        original_sensitivity=original_sensitivity,
        scope=scope_strs,
        scope_hash=scope_hash,
        reason=reason.strip(),
        actor=getpass.getuser(),
        created_at_utc=now,
        expires_at_utc=now + timedelta(seconds=ttl_sec),
    )
    _append_audit_record(state_dir, rec.to_dict())
    return rec


def revoke_egress_authorization(
    *,
    state_dir: Path,
    auth_id: str,
    reason: str,
    clock: Clock | None = None,
) -> dict[str, Any]:
    """Append a revocation record; revocation only tightens policy and needs no confirmation."""
    if not auth_id.strip() or not reason.strip():
        raise InvalidInputError("auth_id and reason must be non-empty")
    payload = {
        "event": "egress_revocation",
        "auth_id": auth_id.strip(),
        "reason": reason.strip(),
        "actor": getpass.getuser(),
        "recorded_at_utc": format_utc((clock or SystemClock()).now_utc()),
    }
    _append_audit_record(state_dir, payload)
    return payload


def verify_egress_authorization(
    *,
    state_dir: Path,
    task_id: str,
    deployment_id: str,
    scope_paths: Sequence[Path],
    destination_provider: str | None = None,
    original_sensitivity: Sensitivity | None = None,
    clock: Clock | None = None,
) -> EgressAuthorizationRecord | None:
    """Verify a non-expired, non-revoked, scope-hash-matching, destination-bound egress authorization."""
    audit_path = state_dir / "telemetry" / "authorizations.jsonl"
    if not audit_path.is_file() or not scope_paths:
        return None
    try:
        current_hash = compute_scope_hash(scope_paths)
    except InvalidInputError:
        # Missing or unsupported scope paths can never match a reviewed scope.
        return None
    now = (clock or SystemClock()).now_utc()

    records: list[dict[str, Any]] = []
    revoked_ids: set[str] = set()
    for line in audit_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict):
            continue
        records.append(obj)
        if obj.get("event") == "egress_revocation" or (
            obj.get("event") == "egress_authorization" and obj.get("revoked") is True
        ):
            rev_id = obj.get("auth_id")
            if isinstance(rev_id, str):
                revoked_ids.add(rev_id)

    latest: EgressAuthorizationRecord | None = None
    for obj in records:
        if obj.get("event") != "egress_authorization":
            continue
        if obj.get("task_id") != task_id or obj.get("deployment_id") != deployment_id:
            continue
        auth_id = str(obj["auth_id"])
        if auth_id in revoked_ids:
            continue
        if destination_provider is not None and obj.get("destination_provider") != destination_provider:
            continue
        if original_sensitivity is not None and obj.get("original_sensitivity") != original_sensitivity.value:
            continue
        expires = parse_utc(str(obj["expires_at_utc"]))
        if now >= expires:
            continue
        if obj.get("scope_hash") != current_hash:
            continue
        latest = EgressAuthorizationRecord(
            auth_id=auth_id,
            task_id=task_id,
            deployment_id=deployment_id,
            destination_provider=str(obj["destination_provider"]),
            original_sensitivity=Sensitivity(str(obj["original_sensitivity"])),
            scope=tuple(str(x) for x in obj.get("scope", [])),
            scope_hash=current_hash,
            reason=str(obj["reason"]),
            actor=str(obj["actor"]),
            created_at_utc=parse_utc(str(obj["created_at_utc"])),
            expires_at_utc=expires,
        )
    return latest
