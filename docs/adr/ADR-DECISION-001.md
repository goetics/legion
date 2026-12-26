# ADR-DECISION-001: Single-Provider `Gemini Decision 2` System One Client

- **Status:** Accepted
- **Date:** `2026-12-25`
- **Decision:** Use **`google/gemini-decision-2`** through `FailoverDecisionClient` with Google Direct first and OpenRouter as the fallback. Defer `TypeSafe Jev 1.16.0 (LTSafe)` and dual-model routing/cascades until an explicit review trigger fires.

---

## Context

`legion` needs fast, structured, low-cost System One discriminative decisions (`noul`, `choice`, `score`) for workflow triage, artifact/diff checks, and escalation routing.

Live Phase 0 wire verification against OpenRouter (`2026-12-25`) confirmed:
- Endpoint: `POST https://openrouter.ai/api/v1/decisions`
- Model slug: `google/gemini-decision-2` (resolved snapshot `google/gemini-decision-2-20261215`, `262,144` context tokens, multimodal input)
- Pricing: `\$0.10 / 1M` input tokens, `\$0` output tokens, no implicit caching
- Zero-data-retention guard: `provider: {"data_collection": "deny"}` supported and enforced

Under `legion`'s expected volume (`5K–50K` billed shared-input requests/month at `~4K` tokens), single-provider `Gemini Decision 2` costs `\$2–\$20/month`. Maintaining a dual-model router or confidence cascade with `TypeSafe Jev 1.16.0` (`\$0.042/1M` list input, `\$0.058/1M` text delta) introduces non-transferable calibration overhead (`H2`), double-billed prefill risk on cascades (`>= 58%` escalation loses money), and extra adapter maintenance that does not pay back at `legion`'s scale.

---

## Decision

1. **Single-Provider Baseline (`google/gemini-decision-2`):**
   - Implement `src/legion/decisions/` using stdlib `urllib.request` with zero new third-party runtime dependencies.
   - `GoogleDirectDecisionClient` posts `model = "gemini-decision-2"`, serialized string `input`, and `questions` (folding `noul` `true_criteria`/`false_criteria` into `instructions`, matching the live-verified `2026-12-25` wire contract where `usage.total_input_tokens` is returned and top-level `model` is omitted) to `https://generativelanguage.googleapis.com/v1beta/decisions`. `OpenRouterDecisionClient` sends the same questions with `state`, `model = "google/gemini-decision-2"`, and `provider = {"data_collection": "deny"}`.
   - The default `direct_first` mode permits one fallback on a missing Google key, HTTP 402, 404, 429 or 5xx, resource exhaustion, an explicitly unavailable model or endpoint, timeout, or transport failure. Set `GEMINI_API_ROUTING_MODE` to `direct_only` or `openrouter_only` to select one endpoint.
   - Batch all independent questions for a shared state into a single `evaluate()` call (compensating for lack of context caching).
   - Hard-reject (`SensitivityError`) any call under `sensitivity == "local_only"` before reading credentials or touching the network.
   - HTTP 400, 401, 403, validation errors, and invalid HTTP 200 responses fail closed. Each evaluation records the final `provider_surface`, `model_version_id`, and any `failover_reason` in one bounded telemetry record.

2. **Strict Calibration Lockfile Invariants:**
   - Normalize Google's `gemini-decision-2-20261215` (or omitted `model` on live `/v1beta/decisions`) to `google/gemini-decision-2-20261215` before checking the pinned snapshot; any explicit drifted or conflicting `model`/`modelVersion` raises `DecisionSchemaError` before any gate runs.
   - Every decision-gated branch must verify a `CalibrationLockfile` checking **all three** fields: `(route_id, question_prompt_hash, model_version_id)` plus `ece_measured <= 0.05` and `n_samples >= 100`.
   - Fail closed (`CalibrationLockfileError`) on any mismatch, version bump, or prompt change until offline recalibration (`python -m legion.decisions.calibrate`) passes.

3. **Primitive-Specific Confidence Gates & Deterministic Guards:**
   - **`noul`:** 3-band (`p >= tau_high` -> `ACCEPT`, `p <= tau_low` -> `REJECT`, middle -> `ESCALATE`).
   - **`choice`:** 2-band + mandatory `"other"` precedence — if `choice == "other"` OR `confidence < choice_tau_confidence`, always `ESCALATE` (never auto-reject on low $p_{\max}$). Every `ChoiceQuestion.options` must include `"other"`, and accepted choices must map through a caller-supplied closed allowlist.
   - **`score`:** Require `confidence >= score_tau_confidence` before branching on `expected_score`; otherwise `ESCALATE`.
   - Pre-compute arithmetic, counts, and UTC dates in Python (`F1`–`F2`), project minimal state (`F3`), use positive single-hop questions (`F4`), and cache `(state_hash, questions_hash, model_version_id)` locally for replay determinism (`F5`).

---

## Explicit Re-Entry Review Trigger (`TypeSafe Jev 1.16.0 LTSafe`)

Trigger an architectural review (not an automatic build) to add a `Jev` adapter behind `DecisionClient` **only if**:
1. **Eligible-Token Economic Trigger:** Measured monthly **eligible `<32K` pure-text input tokens** reach a volume where list savings `(eligible_M_tokens * \$0.058)` exceed actual monthly dual-model engineering and recalibration overhead — e.g., **`>= 8.62B` eligible `<32K` pure-text tokens/month** for `\$500/month` overhead (never triggered on total `GD2` spend, which may be driven by ineligible media or long-context payloads); **OR**
2. **Latency SLA Trigger:** A new `legion` hot-path requires a measured **`< 100 ms` p50** pure-text routing SLA; **OR**
3. **Capability Trigger:** A route requires spatial bounding-box localization (`box` primitive) or a 24-month `LTSafe` weight-stability SLA.
