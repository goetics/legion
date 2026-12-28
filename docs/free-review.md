# Free independent review

Use the [Pi install procedure](pi-runner.md#installation-and-offline-checks) in a trusted environment. Review the role and banlist snapshot against current Ars before use. The registered assignments were checked against Ars revision `131296b` on 2026-12-28. Legion holds a snapshot older than 30 days. Keep one persistent state directory per account and campaign. Preserve the original campaign budget and reconcile the dispatch ledger with its handoffs before routing.

## Readiness and eligibility

```sh
legion worker models --offline --privacy public --kind CODE_REVIEW --author-provider openai --json
legion worker models --privacy public --kind CODE_REVIEW --author-provider openai --json
```

Offline discovery checks local readiness and reports `catalog_unchecked` for OpenRouter. The second command fetches public metadata. `eligible` means eligible for routing. Check `runtime_reason`, `catalog_reason`, `authorization_reason`, `policy_block`, `account_status`, `capacity` and `retry_at_ms`. The authenticated preflight precedes inference. A healthy catalog and positive daily balance leave capacity unknown. Use `--privacy private` only with the exact current agreement and required live privacy evidence.

| Role | Public cold code review |
|---|---|
| `legion_pi_glm` | Candidate at low effort, Decart/fp4. Require a fresh eligible endpoint. A strict ZDR listing alone grants no private access. |
| `legion_pi_ultra`, `legion_pi_super` | Candidates at medium effort. Last documented statuses were -5 and -2. Require fresh status zero. |
| `legion_pi_lightning` | Mechanical implementation only. |
| `legion_pi_particle` | Explicit comparison fixtures only. |
| `legion_pi_qwen` | Requires current Groq account and privacy attestations, free-only billing, active model and explicit zero cost in usage. Missing cost blocks the report. |
| `legion_opencode_hy` | Needs a verified free-only account. Independent review held pending effective model evidence from the client. |
| `legion_opencode_deepseek` | Same client limitation. The Ars unpinned-model regex also matches this ID by prefix. Require a reviewed Ars correction and a fresh audit before admitting it. |
| Prime | Implementation only. |

Google and paid routes are outside this workflow. For direct services attest only settings actually verified for the exact account. The [configuration examples](pi-runner.md#groq-and-opencode) default to denial. For a Pi author supply its original provider and exact registered ID through `--author-model`. Unknown authors and same-family or same-provider reviews are held. Confirm the author against the original receipt. Use explicit role selection or `--pi-model auto` with repeated ordered `--allow-role` flags for only the endpoints approved for this assignment.

## Public synthetic review

Use a disposable repository with a committed `calc.py` and a separate public task file. Supply a self-contained contract, criteria, relevant diff and gate evidence in the task. Check the grant for the entire prompt, named files and applicable tracked instructions. The example targets only a public fixture. Run it only with authorization for the named endpoint and payload. Use a new task ID for genuinely new work.

```sh
set -eu
demo=$(mktemp -d)
repo="$demo/repo"
git init -q "$repo"
printf 'def total(values):\n    return sum(values) + 1\n' > "$repo/calc.py"
git -C "$repo" add calc.py
git -C "$repo" -c user.name=Fixture -c user.email=fixture@example.org commit -qm fixture
printf 'Review the initial implementation. The contract requires the exact sum, including zero for an empty list. Check the offset and propose a regression test.\n' > "$demo/task.txt"
legion worker models --privacy public --repo "$repo" --model legion_pi_glm \
  --kind CODE_REVIEW --author-provider openai --json
legion route --campaign-id demo --task-id total --attempt-id 1 --repo "$repo" \
  --kind CODE_REVIEW --assurance-tier high-assurance --author-provider openai \
  --sensitivity nonsensitive --privacy public --pi-model legion_pi_glm \
  --read calc.py --task-file "$demo/task.txt" --json > "$demo/route.json"
cat "$demo/route.json"
id=$(python3 -c 'import json,sys; print(json.load(sys.stdin)["dispatch_id"])' "$demo/route.json")
status=0
legion worker run --provider pi --dispatch-id "$id" --repo "$repo" --mode review \
  --read calc.py --task-file "$demo/task.txt" --max-turns 3 --timeout-sec 120 \
  --json > "$demo/run.json" || status=$?
python3 - "$demo/run.json" <<'PY'
import json, pathlib, sys
run = json.load(open(sys.argv[1]))
if "error" in run:
    print(run["error"])
    sys.exit(1)
print(run["diagnostics"])
if run["exit_code"] == 0:
    report = json.loads(pathlib.Path(run["report_path"]).read_text())
    assert report["dispatch_id"] == run["dispatch_id"]
    print(json.dumps(report, indent=2))
PY
exit "$status"
```

Inspect the selected model, role, effort and endpoint before launching. Keep state outside the repo. Freeze the checkout and compare the report's candidate HEAD and file hashes against the accepted candidate. Verify citations, findings, limitations and explicit verdict. An exit code of zero can accompany `REQUEST_CHANGES`. Preserve the report and dispatch evidence externally before cleanup. The synthetic example should find the offset at line 2. A public review can satisfy the scoped cold review gate only with full required coverage and an independently checked approval for that digest.

The runner checks the clean committed candidate at route, launch and publication, pins content hashes at read time and requires every declared read. It rejects absent evidence, invalid lines, missing usage, nonzero charges and incomplete streams. Inputs must be tracked UTF-8 text, at most 32 KiB each, within the configured context. A dispatch expires after 15 minutes. Use the same task text and read list at execution. Preserve a pending receipt after a preflight rejection and correct the local issue before using it. Hold expired or uncertain receipts for reconciliation.

## Public excerpts and local sources

For an explicitly cleared public excerpt, commit a small JSON file and supply both `--read excerpt.json` and `--excerpt excerpt.json` at route time. Repeat the read at execution. Use fields `source` (public HTTPS URL), `source_sha256` (lowercase SHA-256 of the source), `first_line`, `last_line` (inclusive), `excerpt` (exact approved text) and `approval` (public approval reference). Check the source digest, lines, publication rights and disclosure scope locally. The runner validates the envelope and frozen bytes. It never fetches the source. Keep ignored and private materials, books, raw transcripts and participant data out of all remote inputs.

A consistency review covers only the supplied evidence. Independent source verification needs an approved local-only reviewer with access to the originals. If an isolated runtime is available, bind a separate local-only dispatch to the exact approved adapter, model, effort, source manifest and authorized output. Use `legion exec` only with that verified adapter, no network, read-only inputs and a fresh context. Require different-family evidence, source locators, counterexamples, reconciliation and retained reports. No qualified local source reviewer ships with this path. Hold the gate until the operator verifies and authorizes one.

## Capacity and recovery

Inspect `diagnostics.http_status`, `limit_scope`, `retry_after_ms`, `retry_at_ms`, `requests`, `retries` and `daily_remaining`. Times ending in `_at_ms` are Unix milliseconds. Inspect `pi_log` in the provider's coordination database for the ordered request ledger. The OpenRouter database is `state/coord.sqlite3` beneath the Legion state root. Groq and OpenCode use `state/pi-groq.sqlite3` and `state/pi-opencode.sqlite3`. Keep the dispatch table, usage and job diagnostics together. A missing terminal record requires reconciliation.

Only explicit machine-readable endpoint congestion with matching model and endpoint can narrow a 429 hold. Unknown and account-wide limits block alternatives during the hold. Honor delta seconds and HTTP-date. Missing 429 delays default to a minute. Malformed headers impose a day. A short classified endpoint delay or pre-stream 502/503/504 may use at most two retries, with the same pin, deadline and request budget. A first-request 429 with 1,000 remaining requests gives no reliable cause. Never infer congestion from a healthy catalog or a smaller prompt.

After a reconciled failed run, repeat the route command with a fresh attempt ID, `--retry-of "$id"` and the explicitly authorized role. Keep scope, author, assurance, privacy and digest fixed. Check the new receipt before launching. No automatic switching after dispatch. At two strikes stop for architect analysis. A final corrective run requires `--pivot-approval` pointing to a trusted JSON attestation with `campaign`, `task`, `prior` (two ordered failed dispatch IDs), `candidate` (bound digest), `role`, `approved_by` equal to `legion_architect`, and `adr` (approved design or slice pivot reference). Verify the ADR and approver independently. The CLI checks the binding, with the operator responsible for authenticity.

**After three strikes, stop.** Preserve the original budget identity, all attempts, reports, rejected candidates and frozen checkpoint. No current Ars procedure grants a fourth attempt. A new SDK, provider, smaller input set or policy approval cannot reopen the slice. A formal change to the Ars retry rule and matching Legion enforcement would need an explicit operator and architect decision covering the original budget, exact checkpoint, additional bounded authority, termination evidence and unchanged gates. Record it before any resumed work. Keep existing counts intact. Separate source and adversarial gates still apply.

## Adversarial qualification

```sh
legion worker qualify-pi --json
legion worker qualify-pi --answers results.json --json
```

The proposed `legion_pi_adversarial_reviewer` is disabled. The offline screen covers contradictions, causal overreach, denominators, counterexamples and source support with five clean controls. Use one fresh blinded session per case. Submit a JSON object with `model`, `endpoint`, `effort`, `suite_digest` and `answers` keyed by case ID. Each answer needs `label` (contradiction, causality, denominator, counterexample, source or clean), `line` equal to 2 and a substantive `reason`. The screen requires five correct detections and zero false positives. Its score never authorizes execution.

Before activation require a separately authorized public synthetic evaluation of the exact model, endpoint and supported effort, repeated held-out blinded cases, independently checked rationales and false-positive estimates, a human role decision and matching Ars role, review prompt and routing policy. Bind the qualification to the approved revision and repeat after changes. Current Pi rejects `ADVERSARIAL_REVIEW`. Public code review cannot clear the research adversarial gate.
