"""Parse structured token usage and report text from worker CLI JSON output."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any

from legion.worker.adapters import WorkerProvider


@dataclass(frozen=True)
class WorkerUsage:
    input_tokens: int | None = None
    cached_input_tokens: int | None = None
    output_tokens: int | None = None
    reasoning_tokens: int | None = None
    total_tokens: int | None = None
    cost_usd: float | None = None

    @property
    def has_tokens(self) -> bool:
        return any(
            v is not None
            for v in (
                self.input_tokens,
                self.cached_input_tokens,
                self.output_tokens,
                self.reasoning_tokens,
                self.total_tokens,
            )
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "input_tokens": self.input_tokens,
            "cached_input_tokens": self.cached_input_tokens,
            "output_tokens": self.output_tokens,
            "reasoning_tokens": self.reasoning_tokens,
            "total_tokens": self.total_tokens,
            "cost_usd": self.cost_usd,
        }


@dataclass(frozen=True)
class ParsedWorkerOutput:
    usage: WorkerUsage | None
    report_text: str | None


def _opt_non_neg_int(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value if value >= 0 else None


def _opt_non_neg_float(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    val = float(value)
    return val if math.isfinite(val) and val >= 0.0 else None


def _add_opt_int(acc: int | None, val: int | None) -> int | None:
    if val is None:
        return acc
    return val if acc is None else acc + val


def _add_opt_float(acc: float | None, val: float | None) -> float | None:
    if val is None:
        return acc
    return val if acc is None else acc + val


def _iter_json_objects(text: str) -> list[dict[str, Any]]:
    objects: list[dict[str, Any]] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or not line.startswith("{"):
            continue
        try:
            parsed = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            objects.append(parsed)
    return objects


def _parse_codex_output(stdout_text: str) -> ParsedWorkerOutput:
    inp: int | None = None
    cached: int | None = None
    out: int | None = None
    reasoning: int | None = None
    found = False

    for obj in _iter_json_objects(stdout_text):
        if obj.get("type") != "turn.completed":
            continue
        usage = obj.get("usage")
        if not isinstance(usage, dict):
            continue
        u_in = _opt_non_neg_int(usage.get("input_tokens"))
        u_cached = _opt_non_neg_int(usage.get("cached_input_tokens"))
        u_out = _opt_non_neg_int(usage.get("output_tokens"))
        u_reason = _opt_non_neg_int(usage.get("reasoning_output_tokens"))
        if any(v is not None for v in (u_in, u_cached, u_out, u_reason)):
            found = True
            inp = _add_opt_int(inp, u_in)
            cached = _add_opt_int(cached, u_cached)
            out = _add_opt_int(out, u_out)
            reasoning = _add_opt_int(reasoning, u_reason)

    if not found:
        return ParsedWorkerOutput(usage=None, report_text=None)

    total = (inp + out) if (inp is not None and out is not None) else None
    return ParsedWorkerOutput(
        usage=WorkerUsage(
            input_tokens=inp,
            cached_input_tokens=cached,
            output_tokens=out,
            reasoning_tokens=reasoning,
            total_tokens=total,
            cost_usd=None,
        ),
        report_text=None,
    )


def _parse_agy_output(stdout_text: str) -> ParsedWorkerOutput:
    payload: dict[str, Any] | None = None
    stripped = stdout_text.strip()
    if stripped:
        try:
            candidate = json.loads(stripped)
            if isinstance(candidate, dict):
                payload = candidate
        except json.JSONDecodeError:
            pass
    if payload is None:
        for obj in reversed(_iter_json_objects(stdout_text)):
            if "usage" in obj or "response" in obj:
                payload = obj
                break
    if payload is None:
        return ParsedWorkerOutput(usage=None, report_text=None)

    report_text: str | None = None
    raw_resp = payload.get("response")
    if isinstance(raw_resp, str) and raw_resp:
        report_text = raw_resp

    raw_usage = payload.get("usage")
    if not isinstance(raw_usage, dict):
        return ParsedWorkerOutput(usage=None, report_text=report_text)

    inp = _opt_non_neg_int(raw_usage.get("input_tokens"))
    cached = _opt_non_neg_int(raw_usage.get("cache_read_tokens"))
    out = _opt_non_neg_int(raw_usage.get("output_tokens"))
    reasoning = _opt_non_neg_int(raw_usage.get("thinking_tokens"))
    total = _opt_non_neg_int(raw_usage.get("total_tokens"))
    if total is None and inp is not None and out is not None:
        total = inp + out

    usage = WorkerUsage(
        input_tokens=inp,
        cached_input_tokens=cached,
        output_tokens=out,
        reasoning_tokens=reasoning,
        total_tokens=total,
        cost_usd=None,
    )
    return ParsedWorkerOutput(usage=usage if usage.has_tokens else None, report_text=report_text)


def _parse_claude_output(stdout_text: str) -> ParsedWorkerOutput:
    payload = next(
        (obj for obj in reversed(_iter_json_objects(stdout_text)) if obj.get("type") == "result"), None
    )
    if payload is None:
        return ParsedWorkerOutput(usage=None, report_text=None)

    raw_result = payload.get("result")
    report_text = raw_result if isinstance(raw_result, str) and raw_result else None
    if report_text is None and payload.get("is_error") is True:
        report_text = f"Claude stopped without a report: {payload.get('subtype')}"
    raw_usage = payload.get("usage")
    if not isinstance(raw_usage, dict):
        return ParsedWorkerOutput(usage=None, report_text=report_text)

    # Claude counts cache reads and writes apart from input_tokens. Codex includes them, and
    # cache_hit_rate divides cached by input, so fold them in here.
    uncached = _opt_non_neg_int(raw_usage.get("input_tokens"))
    cached = _opt_non_neg_int(raw_usage.get("cache_read_input_tokens"))
    cache_write = _opt_non_neg_int(raw_usage.get("cache_creation_input_tokens"))
    inp = _add_opt_int(_add_opt_int(uncached, cached), cache_write)
    out = _opt_non_neg_int(raw_usage.get("output_tokens"))
    details = raw_usage.get("output_tokens_details")
    usage = WorkerUsage(
        input_tokens=inp,
        cached_input_tokens=cached,
        output_tokens=out,
        reasoning_tokens=_opt_non_neg_int(details.get("thinking_tokens"))
        if isinstance(details, dict)
        else None,
        total_tokens=inp + out if inp is not None and out is not None else None,
        cost_usd=_opt_non_neg_float(payload.get("total_cost_usd")),
    )
    return ParsedWorkerOutput(usage=usage if usage.has_tokens else None, report_text=report_text)


def _extract_prime_text(message: dict[str, Any]) -> str | None:
    content = message.get("content")
    if not isinstance(content, list):
        return None
    parts: list[str] = []
    for item in content:
        if isinstance(item, dict) and item.get("type") == "text":
            text = item.get("text")
            if isinstance(text, str) and text:
                parts.append(text)
    if not parts:
        return None
    return "\n".join(parts)


def _parse_prime_output(stdout_text: str) -> ParsedWorkerOutput:
    events = _iter_json_objects(stdout_text)
    if not events:
        return ParsedWorkerOutput(usage=None, report_text=None)

    turn_messages: list[dict[str, Any]] = []
    for obj in events:
        if obj.get("type") == "turn_end":
            msg = obj.get("message")
            if isinstance(msg, dict) and msg.get("role") == "assistant":
                turn_messages.append(msg)

    if not turn_messages:
        for obj in events:
            if obj.get("type") == "agent_end":
                msgs = obj.get("messages")
                if isinstance(msgs, list):
                    turn_messages.extend(
                        msg for msg in msgs if isinstance(msg, dict) and msg.get("role") == "assistant"
                    )

    inp: int | None = None
    cached: int | None = None
    out: int | None = None
    total: int | None = None
    cost: float | None = None
    found = False
    seen_response_ids: set[str] = set()
    last_text: str | None = None

    for msg in turn_messages:
        extracted = _extract_prime_text(msg)
        if extracted is not None:
            last_text = extracted

        resp_id = msg.get("responseId")
        if isinstance(resp_id, str) and resp_id:
            if resp_id in seen_response_ids:
                continue
            seen_response_ids.add(resp_id)

        raw_usage = msg.get("usage")
        if not isinstance(raw_usage, dict):
            continue
        u_in = _opt_non_neg_int(raw_usage.get("input"))
        u_cached = _opt_non_neg_int(raw_usage.get("cacheRead"))
        u_out = _opt_non_neg_int(raw_usage.get("output"))
        u_total = _opt_non_neg_int(raw_usage.get("totalTokens"))
        raw_cost = raw_usage.get("cost")
        u_cost = _opt_non_neg_float(raw_cost.get("total")) if isinstance(raw_cost, dict) else None

        if any(v is not None for v in (u_in, u_cached, u_out, u_total)):
            found = True
            inp = _add_opt_int(inp, u_in)
            cached = _add_opt_int(cached, u_cached)
            out = _add_opt_int(out, u_out)
            total = _add_opt_int(total, u_total)
            cost = _add_opt_float(cost, u_cost)

    if not found:
        return ParsedWorkerOutput(usage=None, report_text=last_text)

    if total is None and inp is not None and out is not None:
        total = inp + out

    return ParsedWorkerOutput(
        usage=WorkerUsage(
            input_tokens=inp,
            cached_input_tokens=cached,
            output_tokens=out,
            reasoning_tokens=None,
            total_tokens=total,
            cost_usd=round(cost, 6) if cost is not None else None,
        ),
        report_text=last_text,
    )


def parse_worker_output(provider: WorkerProvider, stdout_text: str) -> ParsedWorkerOutput:
    """Extract normalized token usage and clean report text from worker stdout."""
    if provider == "codex":
        return _parse_codex_output(stdout_text)
    if provider == "agy":
        return _parse_agy_output(stdout_text)
    if provider == "prime":
        return _parse_prime_output(stdout_text)
    if provider == "claude":
        return _parse_claude_output(stdout_text)
    return ParsedWorkerOutput(usage=None, report_text=None)
