"""Propose-only 3x repeated-failure declarative TOML shims and redacted upstream issue exports."""

from __future__ import annotations

import json
import os
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from legion.domain.errors import InvalidInputError
from legion.worker.diagnostics import FailureClass, load_failure_events

_SIGNATURE_RE = re.compile(r"^[0-9a-f]{16}$")

# Strictly allowed declarative shim keys. Shims can NEVER expand approvals, modify profiles,
# downgrade sensitivity, authorize egress, or weaken review/locked-test/provenance invariants.
_ALLOWED_SHIM_CLASSES: frozenset[FailureClass] = frozenset(
    {
        FailureClass.INVALID_FLAG,
        FailureClass.PROTECTED_PATH_ABORT,
        FailureClass.SANDBOX_DENIED,
        FailureClass.MAX_TURNS,
    }
)


@dataclass(frozen=True)
class ShimProposal:
    signature: str
    provider: str
    model: str
    mode: str
    failure_class: FailureClass
    occurrences: int
    shim_toml: str
    rationale: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "signature": self.signature,
            "provider": self.provider,
            "model": self.model,
            "mode": self.mode,
            "failure_class": self.failure_class.value,
            "occurrences": self.occurrences,
            "shim_toml": self.shim_toml,
            "rationale": self.rationale,
        }


def _build_shim_toml_and_rationale(
    *,
    signature: str,
    provider: str,
    model: str,
    mode: str,
    fclass: FailureClass,
    occurrences: int,
) -> tuple[str, str] | None:
    if fclass not in _ALLOWED_SHIM_CLASSES:
        return None

    header = [
        "# Declarative Legion adapter shim (propose-only; never weakens approvals, profiles, or review/test gates)",
        "schema_version = 1",
        f"signature = {json.dumps(signature)}",
        f"provider = {json.dumps(provider)}",
        f"model = {json.dumps(model)}",
        f"mode = {json.dumps(mode)}",
    ]
    if fclass is FailureClass.INVALID_FLAG:
        body = ["supported_efforts = []"]
        rationale = (
            f"Observed {occurrences}x INVALID_FLAG failures on {provider}/{model} ({mode}). "
            "Omitting --effort prevents CLI rejection while preserving approvals, profiles, and review/test invariants."
        )
    elif fclass is FailureClass.PROTECTED_PATH_ABORT:
        body = [
            'prompt_guards = ["Do not read or access .git/* paths (including .git/HEAD); inspect tracked source files only."]'
        ]
        rationale = (
            f"Observed {occurrences}x PROTECTED_PATH_ABORT failures on {provider}/{model} ({mode}). "
            "Adding a read-only .git/* prompt guard prevents sandbox aborts without relaxing any policy gate."
        )
    elif fclass is FailureClass.SANDBOX_DENIED:
        body = ["supports_implement_shell = false"]
        rationale = (
            f"Observed {occurrences}x SANDBOX_DENIED failures on {provider}/{model} ({mode}). "
            "Marking supports_implement_shell = false excludes this headless adapter from shell-requiring implementation routes."
        )
    elif fclass is FailureClass.MAX_TURNS:
        body = ["default_max_turns = 40"]
        rationale = (
            f"Observed {occurrences}x MAX_TURNS failures on {provider}/{model} ({mode}). "
            "Increasing default_max_turns to 40 reduces premature turn exhaustion without weakening worktree or review checks."
        )
    else:
        return None

    return "\n".join([*header, *body]) + "\n", rationale


def summarize_failures(
    state_dir: Path,
    *,
    min_count: int = 1,
    shim_threshold: int = 3,
) -> list[dict[str, Any]]:
    """Aggregate failures.jsonl by signature and attach propose-only shims at >= shim_threshold."""
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for ev in load_failure_events(state_dir):
        sig = ev.get("signature")
        if isinstance(sig, str) and sig:
            grouped[sig].append(ev)

    rows: list[dict[str, Any]] = []
    for sig, items in sorted(grouped.items(), key=lambda kv: -len(kv[1])):
        count = len(items)
        if count < min_count:
            continue
        latest = items[-1]
        provider = str(latest.get("provider", "unknown"))
        model = str(latest.get("model", "unknown"))
        mode = str(latest.get("mode", "unknown"))
        try:
            fclass = FailureClass(str(latest.get("failure_class", "UNKNOWN")))
        except ValueError:
            fclass = FailureClass.UNKNOWN

        proposal: ShimProposal | None = None
        if count >= shim_threshold:
            built = _build_shim_toml_and_rationale(
                signature=sig,
                provider=provider,
                model=model,
                mode=mode,
                fclass=fclass,
                occurrences=count,
            )
            if built is not None:
                shim_toml, rationale = built
                proposal = ShimProposal(
                    signature=sig,
                    provider=provider,
                    model=model,
                    mode=mode,
                    failure_class=fclass,
                    occurrences=count,
                    shim_toml=shim_toml,
                    rationale=rationale,
                )

        rows.append(
            {
                "signature": sig,
                "count": count,
                "provider": provider,
                "model": model,
                "mode": mode,
                "failure_class": fclass.value,
                "latest_detail": str(latest.get("normalized_detail", "")),
                "last_seen_utc": str(latest.get("recorded_at_utc", "")),
                "shim_proposal": proposal.to_dict() if proposal is not None else None,
            }
        )
    return rows


def apply_proposed_shim(
    *,
    state_dir: Path,
    shims_dir: Path,
    signature: str,
    shim_threshold: int = 3,
) -> Path:
    """Explicitly apply a validated propose-only shim to shims.d/<signature>.toml."""
    worker_markers = ("LEGION_WORKER_ACTIVE", "GEMINI_CODEX_WORKER", "LEGION_AGY_WORKER")
    if any(os.environ.get(m) == "1" for m in worker_markers):
        raise InvalidInputError("Autonomous workers cannot apply shims")
    if not _SIGNATURE_RE.fullmatch(signature):
        raise InvalidInputError(f"Invalid shim signature format: {signature!r}")
    for row in summarize_failures(state_dir, min_count=shim_threshold, shim_threshold=shim_threshold):
        if row["signature"] == signature:
            prop = row["shim_proposal"]
            if prop is None:
                raise InvalidInputError(
                    f"Failure signature {signature!r} ({row['failure_class']}) is not eligible for an automatic shim"
                )
            shims_dir.mkdir(parents=True, exist_ok=True)
            resolved_dir = shims_dir.resolve()
            out_path = (resolved_dir / f"{signature}.toml").resolve()
            if not out_path.is_relative_to(resolved_dir):
                raise InvalidInputError("Shim path escapes shims directory")
            out_path.write_text(str(prop["shim_toml"]), encoding="utf-8")
            return out_path
    raise InvalidInputError(
        f"No actionable shim proposal found for signature {signature!r} (requires >= {shim_threshold} occurrences)"
    )


def export_failure_report_markdown(state_dir: Path, signature: str) -> str:
    """Emit a redacted Markdown issue brief for upstream improvement in goetics/legion or goetics/ars."""
    rows = summarize_failures(state_dir, min_count=1, shim_threshold=3)
    match = next((r for r in rows if r["signature"] == signature), None)
    if match is None:
        raise InvalidInputError(f"Failure signature {signature!r} not found in failures.jsonl")
    lines = [
        f"# Legion Failure Report `{signature}`",
        "",
        f"- **Failure Class:** `{match['failure_class']}`",
        f"- **Occurrences:** `{match['count']}` (last seen: `{match['last_seen_utc']}`)",
        f"- **Target:** `provider={match['provider']}`, `model={match['model']}`, `mode={match['mode']}`",
        f"- **Redacted Detail:** `{match['latest_detail']}`",
    ]
    if match["shim_proposal"] is not None:
        lines.extend(
            [
                "",
                "## Proposed Temporary Shim",
                "",
                str(match["shim_proposal"]["rationale"]),
                "",
                "```toml",
                str(match["shim_proposal"]["shim_toml"]).rstrip(),
                "```",
            ]
        )
    return "\n".join(lines) + "\n"
