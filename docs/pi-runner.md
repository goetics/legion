# Pi workers

Legion routes and claims a dispatch, prepares the detached worktree, runs the child under its existing process-group timeout, checks the worktree and records usage. The upstream Pi Agent SDK runs the tool loop. Pi AI streams Chat Completions. See [ADR-002](adr/ADR-002-pi.md).

## Installation and offline checks

Use a source checkout, Python 3.12+, Node 22.19+ and Linux bubblewrap with user and network namespaces. Pi is optional. The npm lock pins both SDK packages at 1.12.0. Install before opening an untrusted workspace.

```sh
uv sync --locked
npm ci --prefix src/legion/worker/pi --ignore-scripts --no-audit
make check-pi
```

The optional check-pi target runs make check, descriptor safety tests, synthetic SSE replay and worktree integration. It requires bubblewrap and Linux procfs. For the stock comparison install the upstream coding agent separately into a disposable directory. Only the comparison reads its prompt builder and stock tool definitions.

```sh
stock=$(mktemp -d)
npm install --prefix "$stock" --ignore-scripts --no-audit @earendil-works/pi-coding-agent@1.12.0
node --no-warnings tests/pi/overhead.mjs "$stock/node_modules/@earendil-works/pi-coding-agent"
```

## Dispatch

Supply `OPENROUTER_API_KEY` or `LEGION_OPENROUTER_API_KEY` through the existing Legion environment or private secrets file. The runner gets the key via stdin. The SDK runs without interactive settings, extensions, skills, MCP, session history or compaction.

To reuse an existing Pi 1.12.0 login, set `auth = "pi"` under `[pi]`. This explicitly selects Pi's read-only auth command outside the worktree. It resolves only OpenRouter, disables refresh and passes the result through a private pipe. It never falls back to another account. Check local readiness with `pi auth check --provider openrouter --no-refresh`. The authenticated `/key` preflight checks server acceptance before any prompt leaves the machine. A ready local login can still fail server authentication. If that happens, reauthenticate with `pi auth login openrouter` or use the Legion credential source.

```toml
[pi]
auth = "pi"
```

```sh
uv run --no-sync legion worker models --privacy public --json
uv run --no-sync legion worker models --privacy private --json
uv run --no-sync legion worker models --model legion_pi_lightning --privacy public --json
```

Discovery refreshes the public catalog, endpoint and ZDR feeds. Eligibility means the metadata passed. Account filters and upstream availability still apply. A public grant covers the prompt, instructions, files, tool results and any attachments. Check that scope before use.

This example assumes a disposable, committed public fixture containing `calc.py`, `api.py` and `checks.py`. Run from the Legion checkout. Keep the state directory outside the fixture.

```sh
repo=/path/to/public-fixture
dispatch=$(uv run --no-sync legion route --campaign-id demo --task-id fix --attempt-id 1 \
  --sensitivity nonsensitive --privacy public --kind IMPLEMENTATION --repo "$repo" \
  --pi-model nvidia/nemotron-3.5-lightning:free --json | python3 -c 'import json,sys; print(json.load(sys.stdin)["dispatch_id"])')
uv run --no-sync legion worker run --provider pi --dispatch-id "$dispatch" --repo "$repo" \
  --mode implement --owned calc.py --read api.py --locked-test checks.py \
  --gate 'python3 checks.py' --max-turns 5 --timeout-sec 120 --on-zero accept --json <<'TASK'
Correct the offset in total and verify the empty and nonempty cases.
TASK
```

Use a fresh attempt ID for each new run. `--pi-model` accepts a registered exact ID, role or `auto`. Auto checks current metadata and prefers Nemotron. A worker override must match the dispatch. `legion exec` cannot execute Pi dispatches. A review requires `--kind CODE_REVIEW --author-provider` with an independent author and `--mode review`. Legion checks the persisted author when claiming the dispatch. Older review receipts without an author require a new attempt. Supply only explicitly readable files. Omit paths for supplied-context analysis. Use `legion worktree patch` after successful checks.

| Role | OpenRouter model | Reasoning | Initial assignment | Allowed data | Sensitive? |
|---|---|---|---|---|---|
| legion_pi_ultra | nvidia/nemotron-3-ultra-550b-a55b:free | medium | design or review trial | Public only | No |
| legion_pi_super | nvidia/nemotron-3.5-super-vl:free | enabled | coding and navigation | Public only | No |
| legion_pi_lightning | nvidia/nemotron-3.5-lightning:free | disabled | mechanical edits | Public only | No |
| legion_pi_particle | particle-ai/particle-1:free | low | explicit comparison | Public only | No |
| legion_pi_glm | z-ai/glm-5.3:free | low | Decart strict ZDR | Private with current approval | No |

On 2026-12-28 the endpoint feed returned status -5 for Ultra, -2 for Super and 0 for the others. Nonzero statuses are held. NVIDIA trial endpoints disclose security logging and product improvement. Only public or synthetic material is appropriate. Strict data collection filters may yield no eligible endpoint. Prime remains the native default for nonsensitive implementation. Its hosted free catalog labels INTELLECT-4 non-ZDR. No comparative quality ranking is established.

## Policy and data boundaries

**No listed free endpoint is approved for sensitive data.** Keep credentials, personal information, confidential infrastructure and proprietary material out of these requests. This includes tool output and repository instructions. Private code requires a separate approval. A public repository alone gives no assurance about the contents of a task.

Pi defaults to private. Explicit `--privacy public` and `--sensitivity nonsensitive` are required for public execution. Global and matching directory rules can tighten the grant. Supply `--repo` at route time to bind the directory. Supply `--parent-dispatch-id` for delegated work. Prior attempts for the same task and a declared parent constrain later dispatches. Restricted and local-only classifications exclude Pi before discovery. Existing callers using only the legacy sensitivity contract retain its routing. Explicit private requests cannot fall back to unverified cloud workers.

```toml
[pi]
context = 65536
max_tokens = 8192

[privacy.workspaces]
"/work/private" = "private"

[privacy.repositories]
"/work/private/regulated" = "restricted"
```

A private dispatch additionally requires an operator-reviewed endpoint agreement, a current strict ZDR match and request-level ZDR. Each inference attempt, including retries, checks expiry and refreshes the public ZDR row without credentials before reserving quota or sending the body. The only candidate is Decart GLM. Verify account-wide ZDR only, exclude safety retention, turn off response caching, logging and product improvement, disable BYOK, and explicitly accept documented legal exceptions. Confirm the exact endpoint's no-improvement terms. The following example is deliberately incomplete. A missing or expired approval blocks execution.

```toml
[pi.private]
model = "z-ai/glm-5.3:free"
endpoint = "decart/fp4"
source = "https://example.com/replace-with-reviewed-agreement"
verified_at = "YYYY-MM-DD"
no_training = false
no_improvement = false
zdr_only = false
no_logging = false
no_byok = false
accept_legal_exceptions = false
```

Approval expires after 30 days. Account settings are operator attestations. The runner checks the exact endpoint and live ZDR row, including safety retention and implicit caching, before key access. Every inference attempt pins the model and endpoint, disables fallback, requires parameters, denies collection and caps prompt, completion and request prices at zero. Requests carry `usage.include`. Private traffic adds `provider.zdr=true`. See [OpenRouter ZDR](https://openrouter.ai/docs/guides/features/zdr), [data collection](https://openrouter.ai/docs/guides/privacy/data-collection) and [response caching](https://openrouter.ai/docs/guides/features/response-caching).

## Tools, verification and telemetry

The system message contains a short instruction and applicable tracked AGENTS.md files for the root and authorized paths. The user message carries the existing Legion scope and task. Read-only review offers only `read`. Implementation adds exact-match `edit` for existing owned files, exclusive `write` for missing owned files and argument-free `verify`. The runner pins directory descriptors, rejects symlinks, hard links and hidden paths, and limits files to 32 KiB. It atomically replaces edits without truncating the original inode. Use small text files with existing parent directories. No model-controlled shell, search, arbitrary filesystem traversal or network tools.

The gate is an operator-supplied trusted command in a read-only workspace with isolated network, minimal environment and a 30-second timeout. The model gets pass/fail only. A final gate runs independently of tool use. A failed check prevents extraction. This profile expects system tools under /usr and does not bind personal environments. If namespaces are unavailable, verification fails closed.

The JSON result contains diagnostics and normal Legion usage. The final answer lives in `report.txt`. Prompt, reasoning and tool bodies stay out of normal logs. Input tokens include cached tokens. Output includes reasoning. Missing fields stay unknown. Prompt estimates divide serialized UTF-8 bytes by four, rounded up. A conservative byte ceiling protects context. There is no automatic summarization.

The same Legion state directory coordinates account reservations across processes. Local limits are two concurrent requests, 20/minute and 50 per rolling day. The authenticated key check can lower the task budget. Default timeout is 300 seconds, maximum 30 requests, 15 by default. Only pre-stream 502/503/504 responses get up to two jittered retries. A 429 imposes a shared cooldown respecting Retry-After. SIGTERM and SIGINT cancel the dispatch during startup or execution and reap its process group. Failed worktrees retain partial files for diagnosis. The runner never unlinks a failed write by name. Only a completed worker publishes its staged report. A timeout, missing usage, malformed tool call, refusal, incomplete stream or gate failure terminates the run. Inspect `diagnostics.error` before scheduling a new attempt. A 404 can mean the provider cannot satisfy the combined privacy, price and capability filters.

## Evaluation

```sh
uv run --no-sync python tests/pi/evaluate.py --model legion_pi_lightning --case fix
uv run --no-sync python tests/pi/evaluate.py --model legion_pi_lightning --case fix --live
```

The second command spends up to five Pi requests on a synthetic fixture. Start with one run. Compare `prime`, `legion_pi_ultra`, `legion_pi_super`, `legion_pi_lightning` and `legion_pi_particle` as eligibility and quota permit. Cases are `fix`, `feature`, `tests`, `refactor`, `review` and `design`. Prime supports implementation cases. Review and design use structured reports with basic validation. Manually inspect semantic correctness, introduced defects and instruction adherence. Prime's turn count is an upper bound on autonomous turns, so the actual request count is unknown.

| Offline prompt comparison | System bytes | Schema bytes | Estimated first input |
|---|---:|---:|---:|
| Stock Pi, stock tools | 2,613 | 2,841 | 1,409 |
| Stock prompt, scoped tools | 2,613 | 711 | 876 |
| Minimal | 110 | 711 | 239 |
| Minimal with selective verification instruction | 110 | 711 | 251 |

The comparison uses a synthetic task and one repository instruction. Stock sizes depend on installed paths. The minimal wire payload reduced input bytes by 73% with tools held constant. The synthetic replay used four requests, three tools and one successful gate. The full dispatch fixture used three requests, two tools, verified the edit and extracted a patch. Fixture usage values test accounting. The live synthetic pilot stopped at OpenRouter authentication before inference. No live quality, latency or cost estimates are available.

## Additional providers

The table describes permitted use by endpoint. Private approval covers ordinary private code under the stated conditions. The Legion Pi worker supports OpenRouter only. Groq and OpenCode require their own clients and account controls.

| Service | Free endpoint | Allowed data | Sensitive? |
|---|---|---|---|
| Native Prime | INTELLECT-4 | Public only, non-ZDR | No |
| OpenRouter | INTELLECT-4, Flint 1.1 | Public only | No |
| Groq | Qwen 3.8 27B | Private with account ZDR enabled | No |
| Groq | GPT-OSS 120B and 20B | Public only pending cache review | No |
| OpenCode | DeepSeek V4.1 Flash 1214 Free, HY4.1 Flash Free | Private chat via OpenCode only | No |
| OpenCode | Nemotron Lightning and Super VL, Big Pickle, Flint, Tidepool, Iceman, Muse Ember | Public only, retention or improvement exceptions | No |
| OpenCode | MiMo-V2.6-Flash Free, Jev 1.13 Free | Public only pending endpoint review | No |

The provider seam is the Pi AI provider factory, explicit model registry, preflight and transport policy. Keep the same agent, tools and worker lifecycle. Each new provider needs a fixed origin, credential binding, independent quota, pricing guard, endpoint approval and serialized-wire tests.

[Groq](https://console.groq.com/docs/your-data) supports account ZDR for both GPT-OSS 120B and Qwen 3.8 27B. Pi 1.12.0 includes `groqProvider` with `GROQ_API_KEY`. The integration needs an independently verified free-only account or explicit billing authorization, authenticated model availability, 10 RPM, 100 requests/day and token ceilings. [Prompt caching](https://console.groq.com/docs/prompt-caching) lists GPT-OSS 120B and 20B with two-hour idle expiry. Confirm its ZDR interaction before private use. For private Qwen use, confirm that the active account has ZDR enabled. No per-request free price ceiling was verified.

[OpenCode](https://opencode.ai/docs/console/models/) confirms ZDR and no training for `deepseek-v4.1-flash-free` and `hy4-flash-free`. Free chat requires OpenCode itself. Its privacy table excludes NVIDIA trials and Flint from private use. Batch requests and results can persist for about 30 days even when chat has ZDR. An independent OpenCode adapter would need explicit client authorization, local session controls, tool isolation and separate quota enforcement. Pi does not impersonate that client.
