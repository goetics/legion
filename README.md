# legion

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/legion-lockup-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/legion-lockup-light.svg">
    <img src="assets/legion-lockup-light.svg" alt="legion" width="240">
  </picture>
</p>

**Status:** `experimental`

Quota-aware routing, atomic leases, and DuckDB telemetry for multi-agent coding swarms—paired with the `legion` orchestrator skill in [goetics/ars](https://github.com/goetics/ars).

## Scope (v1)

`legion` v1 is a local CLI sidecar that owns deterministic provider state and accounting:

- **Quota polling & circuit breaker:** Normalizes live quota from `agy usage --json` (Google Antigravity) and `codex app-server` JSON-RPC (OpenAI Codex) with monotonic snapshot ordering and stale fallback.
- **Pace-ratio routing & atomic leases:** Enforces sensitivity gates (`local_only`, `nonsensitive` PRIME-first, `in_house`), cross-provider review independence, integer basis-point reserve floors (`1500` bps weekly, `8800` bps Google 5h cliff, `350k` OpenAI token guard), and atomic SQLite WAL admission (`state/coord.sqlite3`) so concurrent workers do not stampede quota.
- **Zero-lock telemetry & DuckDB reporting:** Appends bounded single-write `O_APPEND` JSONL logs (`tasks`, `attempts`, `quota_snapshots`) and queries them via lazy-loaded DuckDB.

Campaign decomposition, worktree orchestration, and agent prompts live in [goetics/ars](https://github.com/goetics/ars). An async Streamable HTTP MCP control plane (`legion serve --mcp`) is planned for M4.

## Gemini transport

For `google/gemini-*` work, use the `agy` harness when it covers the task. Programmatic calls through `GeminiApiClient` and `legion decide` default to `google_direct_then_openrouter`. They try Google Direct first and use OpenRouter for eligible failures. Worker selection still prefers PRIME for `nonsensitive` tasks and balances Codex and `agy` as equal peers by quota.

Set `routing_mode` under `[gemini]` in `config.toml`. The `GEMINI_API_ROUTING_MODE` environment variable overrides the file.

| Mode | API behavior |
| --- | --- |
| `direct_first` (default) | Try Google Direct, then OpenRouter on a missing Google key, billing or quota failure, unavailable model or endpoint, server error, timeout, or connection failure. |
| `direct_only` | Use Google Direct exclusively. |
| `openrouter_only` | Use OpenRouter exclusively with data collection denied. |

Google uses `GEMINI_API_KEY` or `GOOGLE_API_KEY`. OpenRouter uses `LEGION_OPENROUTER_API_KEY` or `OPENROUTER_API_KEY`. When unset in the environment, `legion` falls back to `$XDG_CONFIG_HOME/legion/secrets.env` (`~/.config/legion/secrets.env`, `chmod 600`, overridable via `LEGION_SECRETS_FILE`) without mutating process env. HTTP 400, 401, 403 and malformed successful responses stop the request. Both APIs reject `local_only` before reading credentials or `secrets.env`.

## Install

```bash
uv tool install -e .
```

Routing and direct workers require explicit provider and model approvals. For example, to allow a Codex implementation, put this in `~/.config/legion/config.toml` and enable the adapter if disabled.

```toml
[approvals]
providers = ["openai"]
models = ["gpt-6.2-sol"]

[adapters.codex]
enabled = true
default_model = "gpt-6.2-sol"
```

Direct workers need `--model` or an adapter default. Reviews need the author's model or, when routing, an author dispatch ID. Use `--no-shell-required` only for tasks that can run without a shell. Dispatches created before policy context was stored must be routed again with a new attempt ID.

`route --explain` checks live eligibility and may refresh quota data. It acquires no lease or dispatch. Among eligible metered adapters, profile preferences rank listed adapters first. Tight budgets favor the largest projected weekly balance before pace scoring. Variant fallback stays within the target variant unless the profile permits a lower one for that tier.

## CLI Loop

```bash
# 1. Inspect live or cached provider quota
legion quota --json

# 2. Select provider/model and acquire an atomic dispatch (+ lease for metered cloud)
legion route --campaign-id my-camp --task-id slice-01 --attempt-id a1 \
  --kind IMPLEMENTATION --sensitivity in_house --json

# 2b. Optional: execute an external worker CLI through Legion (enforces harness binary,
#     auto-renews lease, reaps process group on timeout/signal, and records duration)
legion exec --dispatch-id <dispatch_id> --json -- codex exec --model gpt-6.2-sol ...

# Optional: extend a long-running lease or cancel an aborted dispatch
legion lease renew  --lease-id <lease_id> --extend-sec 1800 --json
legion lease cancel --lease-id <lease_id> --reason "aborted" --json

# 3. Record attempt and terminal task telemetry (marks lease for post-poll release)
#    After `legion exec`, --dispatch-id auto-fills metadata and measured duration:
legion record --event attempt --dispatch-id <dispatch_id> --outcome ACCEPTED --json

legion record --event task --campaign-id my-camp --task-id slice-01 \
  --kind IMPLEMENTATION --status COMPLETED --final-provider openai \
  --final-model openai/gpt-6.2-sol --json

# 4. Query first-pass acceptance, correction cycles vs. stalls, and weekly reserve burn
legion report --since 14d --json
```

### Claude workers

`legion worker run --provider claude` requires an enabled Claude adapter and approvals for Anthropic and the chosen model. It runs one Claude Code job and saves its token use to `usage.json` in the job directory:

```bash
legion worker run --provider claude --mode review --repo . --task-file task.md \
  --model claude-sonnet-5.6 --author-model gpt-6.2-sol --json
```

- **Isolation:** implement jobs run Bash inside Claude Code's sandbox and refuse to start without it. Review jobs only get tools that read. Both skip the user's and the project's Claude customizations, including `CLAUDE.md`, so put any rules the worker needs in the task.
- **Routing:** `legion route` doesn't select Claude or poll its quota, so `--dispatch-id` doesn't apply. To include a run in `legion report`, pass its token counts to `legion record --event attempt --provider anthropic`.
- **Cost:** `cost_usd` is Claude Code's estimate at API prices, not what a subscription is billed.

Exit codes: `0` success, `2` invalid input/config/policy, `3` no eligible provider (hard constraints / review deadlock), `4` quota unavailable, `5` storage/query error, `6` worker execution failed/timed out/interrupted.

## Development

```bash
uv sync --dev
make check
```
