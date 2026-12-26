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

## Install

```bash
uv tool install -e .
```

## CLI Loop

```bash
# 1. Inspect live or cached provider quota
legion quota --json

# 2. Select provider/model and acquire an atomic dispatch (+ lease for metered cloud)
legion route --campaign-id my-camp --task-id slice-01 --attempt-id a1 \
  --kind IMPLEMENTATION --sensitivity in_house --json

# 2b. Optional: execute an external worker CLI through Legion (enforces harness binary,
#     auto-renews lease, reaps process group on timeout/signal, and records duration)
legion exec --dispatch-id <dispatch_id> --json -- prime-agent ...

# Optional: extend a long-running lease or cancel an aborted dispatch
legion lease renew  --lease-id <lease_id> --extend-sec 1800 --json
legion lease cancel --lease-id <lease_id> --reason "aborted" --json

# 3. Record attempt and terminal task telemetry (marks lease for post-poll release)
#    After `legion exec`, --dispatch-id auto-fills metadata and measured duration:
legion record --event attempt --dispatch-id <dispatch_id> --outcome ACCEPTED --json

legion record --event task --campaign-id my-camp --task-id slice-01 \
  --kind IMPLEMENTATION --status COMPLETED --final-provider google \
  --final-model google/gemini-4-helium --json

# 4. Query first-pass acceptance, correction cycles vs. stalls, and weekly reserve burn
legion report --since 14d --json
```

Exit codes: `0` success, `2` invalid input/config/policy, `3` no eligible provider (hard constraints / review deadlock), `4` quota unavailable, `5` storage/query error, `6` worker execution failed/timed out/interrupted.

## Development

```bash
uv sync --dev
make check
```
