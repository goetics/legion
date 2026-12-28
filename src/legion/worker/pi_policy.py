"""Pi endpoint admission and discovery. Only public metadata is fetched here."""

import http.client
import json
import shutil
import sqlite3
import subprocess
import tempfile
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

from legion.config import LegionConfig, load_secret_env
from legion.domain.errors import ExecPolicyError, InvalidInputError, NoEligibleProviderError
from legion.domain.models import (
    PI_PROVIDERS,
    AssuranceTier,
    DispatchRecord,
    Privacy,
    Provider,
    RouteRequest,
    Sensitivity,
    TaskKind,
)
from legion.worker import pi_review, pi_runtime
from legion.worktree.guard import _git
from legion.worktree.policy import validate_repo_rel_path

SDK = Path(__file__).with_name("pi")
RUNNER = SDK / "runner.mjs"
POLICY_DATE = date(2026, 12, 28)


@dataclass(frozen=True)
class PiModel:
    role: str
    id: str
    effort: str
    tag: str
    context: int = 1_000_000
    max_output: int = 65_536
    reasoning: str = "effort"
    provider: Provider = Provider.OPENROUTER

    @property
    def family(self) -> str:
        return (
            self.id.split("/")[1].split("-")[0]
            if self.provider is Provider.OPENCODE
            else self.id.split("/")[0]
        )

    @property
    def review_capable(self) -> bool:
        return self.role not in {"legion_pi_lightning", "legion_pi_particle"}


MODELS = (
    PiModel("legion_pi_ultra", "nvidia/nemotron-3-ultra-550b-a55b:free", "medium", "nvidia"),
    PiModel(
        "legion_pi_super",
        "nvidia/nemotron-3.5-super-vl:free",
        "medium",
        "nvidia",
        max_output=131072,
        reasoning="enabled",
    ),
    PiModel(
        "legion_pi_lightning",
        "nvidia/nemotron-3.5-lightning:free",
        "low",
        "nvidia/nvfp4",
        reasoning="disabled",
    ),
    PiModel("legion_pi_particle", "particle-ai/particle-1:free", "low", "particle-ai/fp8", 1048576, 943718),
    PiModel("legion_pi_glm", "z-ai/glm-5.3:free", "low", "decart/fp4", 1048576, 943718),
)


DIRECT_MODELS = (
    PiModel("legion_pi_qwen", "qwen/qwen3.8-27b", "low", "groq", 131072, 16384, provider=Provider.GROQ),
    PiModel(
        "legion_opencode_deepseek",
        "opencode/deepseek-v4.1-flash-free",
        "low",
        "opencode",
        200000,
        32000,
        provider=Provider.OPENCODE,
    ),
    PiModel(
        "legion_opencode_hy",
        "opencode/hy4-flash-free",
        "low",
        "opencode",
        1048576,
        65536,
        provider=Provider.OPENCODE,
    ),
)


def resolve_model(slug: str) -> PiModel:
    for model in MODELS + DIRECT_MODELS:
        if slug in (model.id, model.role):
            return model
    raise InvalidInputError("Select a registered free Pi model or role")


def assignment(
    model: PiModel, kind: TaskKind, author: Provider | None, author_model: str | None
) -> str | None:
    if kind is TaskKind.IMPLEMENTATION:
        return None
    if kind is TaskKind.ADVERSARIAL_REVIEW:
        return "adversarial_role_unapproved"
    if kind is not TaskKind.CODE_REVIEW:
        return "unsupported Pi task kind"
    if author is None or author is model.provider:
        return "Pi review requires an independent author provider"
    if author in PI_PROVIDERS:
        if not author_model:
            return "independent author model required"
        source = resolve_model(author_model)
        if source.provider is not author or source.id != author_model or source.family == model.family:
            return "independent author family required"
    elif author_model or author not in {Provider.PRIME, Provider.OPENAI, Provider.GOOGLE}:
        return "unverified author family"
    if not model.review_capable:
        return "role_not_review_capable"
    if model.provider is Provider.OPENCODE:
        return "unverified_effective_model"
    return None


def public_data(path: str) -> Any:
    connection = http.client.HTTPSConnection("openrouter.ai", timeout=8)
    try:
        connection.request("GET", "/api/v1" + path, headers={"Accept": "application/json"})
        response = connection.getresponse()
        if response.status != 200:
            raise OSError("rate_limited" if response.status == 429 else "catalog_unavailable")
        return json.loads(response.read(16_777_216))["data"]
    finally:
        connection.close()


def fetch_endpoint(model: PiModel) -> dict[str, Any]:
    data = public_data(f"/models/{model.id}/endpoints")
    if data["id"] != model.id:
        return {}
    return next((e for e in _records(data["endpoints"]) if e["tag"] == model.tag), {})


def zero_price(pricing: object) -> bool:
    if not isinstance(pricing, dict) or not {"prompt", "completion"} <= pricing.keys():
        return False
    return all(str(value) in {"0", "0.0"} for value in pricing.values())


def approved(model: PiModel, policy: dict[str, Any]) -> bool:
    """An operator attests to the account settings and the exact endpoint agreement."""
    if (model.provider is Provider.OPENROUTER and model.role != "legion_pi_glm") or not policy:
        return False
    try:
        verified = date.fromisoformat(policy["verified_at"])
    except (KeyError, ValueError, TypeError):
        return False
    return (
        0 <= (datetime.now(UTC).date() - verified).days <= 30
        and (
            policy.get("model") == model.id
            or (
                model.provider is Provider.OPENCODE
                and "model" not in policy
                and isinstance(policy.get("models"), list)
                and model.id in policy["models"]
            )
        )
        and policy.get("endpoint") == model.tag
        and str(policy.get("source", "")).startswith("https://")
        and all(
            policy.get(field) is True
            for field in (
                "no_training",
                "no_improvement",
                "zdr_only",
                "no_logging",
                "no_byok",
                "accept_legal_exceptions",
            )
        )
    )


def endpoint_policy(model: PiModel, config: LegionConfig) -> dict[str, Any]:
    if model.provider is Provider.GROQ:
        return config.pi_groq
    if model.provider is Provider.OPENCODE:
        return config.pi_opencode
    return config.pi_private


def admission(model: PiModel, privacy: Privacy, config: LegionConfig) -> str | None:
    policy = endpoint_policy(model, config)
    if not 0 <= (datetime.now(UTC).date() - POLICY_DATE).days <= 30:
        return "stale_role_policy"
    if privacy not in {Privacy.PUBLIC, Privacy.PRIVATE}:
        return "privacy_ineligible"
    if (
        model.provider is not Provider.OPENROUTER
        and policy.get("free_only") is True
        and not approved(model, policy)
    ):
        return "unverified_direct_account"
    if privacy is Privacy.PRIVATE and not approved(model, policy):
        return "privacy_ineligible: endpoint lacks current approval"
    if model.provider is not Provider.OPENROUTER:
        if policy.get("free_only") is not True:
            return "no_free_endpoint: free account confirmation required"
        if model.role == "legion_opencode_deepseek":
            return "banlist_conflict: deepseek_v4_unpinned_or_old_snapshot"
        if model.provider is Provider.OPENCODE and not shutil.which("opencode"):
            return "missing_opencode"
    return None


def _records(data: object) -> list[dict[str, Any]]:
    if not isinstance(data, list) or not all(isinstance(row, dict) for row in data):
        raise ValueError("Malformed OpenRouter record list")
    return data


def strict_zdr(model: PiModel, rows: object) -> bool:
    try:
        records = _records(rows)
    except ValueError:
        return False
    return any(
        row.get("model_id") == model.id
        and row.get("tag") == model.tag
        and row.get("safety_retention") is False
        and row.get("supports_implicit_caching") is False
        and eligibility(model, row, Privacy.PUBLIC) is None
        for row in records
    )


def eligibility(model: PiModel, endpoint: dict[str, Any], privacy: Privacy) -> str | None:
    if privacy is not Privacy.PUBLIC:
        return "privacy_ineligible"
    if not endpoint:
        return "no_free_endpoint"
    if endpoint.get("model_id") != model.id or endpoint.get("tag") != model.tag:
        return "endpoint_mismatch"
    if not zero_price(endpoint.get("pricing")):
        return "paid_endpoint"
    params = endpoint.get("supported_parameters")
    if not isinstance(params, list) or "tools" not in params:
        return "unsupported_tools"
    if (
        not {"max_tokens", "reasoning", "temperature", "top_p"} <= set(params)
        or type(endpoint.get("context_length")) is not int
        or endpoint["context_length"] < model.context
        or type(endpoint.get("max_completion_tokens")) is not int
        or endpoint["max_completion_tokens"] < model.max_output
    ):
        return "unsupported_config"
    if model.reasoning == "effort" and "reasoning_effort" not in params:
        return "unsupported_config"
    if type(endpoint.get("status")) is not int or endpoint["status"] != 0:
        return "unavailable"
    return None


def _catalog(
    privacy: Privacy,
    *,
    model_id: str | None = None,
    policy: dict[str, Any] | None = None,
    config: LegionConfig | None = None,
    offline: bool = False,
) -> list[dict[str, Any]]:
    """Join the exact endpoint pair. An absent ZDR row never implies a guarantee."""
    if privacy in {Privacy.LOCAL_ONLY, Privacy.RESTRICTED}:
        raise InvalidInputError("privacy_ineligible: external discovery disabled")
    config = config or LegionConfig(pi_private=policy or {})
    policy = config.pi_private
    selected = resolve_model(model_id) if model_id else None
    direct = []
    for model in DIRECT_MODELS:
        if selected and selected != model:
            continue
        agreement = endpoint_policy(model, config)
        reason = admission(model, privacy, config)
        verified = approved(model, agreement)
        direct.append(
            {
                "model": model.id,
                "role": model.role,
                "provider": model.provider,
                "endpoint": model.tag,
                "context": model.context,
                "max_output": model.max_output,
                "tools": model.provider is Provider.GROQ,
                "status": None,
                "free": agreement.get("free_only") is True,
                "zdr_listed": None,
                "zdr_enforced": False,
                "private_approval": verified,
                "sources": [agreement["source"]] if verified else [],
                "training": "no" if verified else "unknown",
                "content_retention": "zdr" if verified else "unknown",
                "product_improvement": "no" if verified else "unknown",
                "policy_verified_at": agreement.get("verified_at") if verified else None,
                "policy_stale": not verified,
                "eligible": reason is None,
                "reason": reason,
                "availability": "checked at launch",
            }
        )
    if selected in DIRECT_MODELS:
        return direct
    try:
        catalog = [] if offline else _records(public_data("/models"))
        zdr = [] if offline else _records(public_data("/endpoints/zdr"))
        by_id = {m["id"]: m for m in catalog}
        results = []
        for model in MODELS:
            if selected and model != selected:
                continue
            row = by_id.get(model.id, {})
            endpoint = fetch_endpoint(model) if row else {}
            listed = strict_zdr(model, zdr)
            verified = approved(model, policy or {})
            private_ok = privacy is Privacy.PRIVATE and verified and listed
            reason = eligibility(model, endpoint, Privacy.PUBLIC if private_ok else privacy)
            if offline:
                reason = "catalog_unchecked"
            elif not reason and not zero_price(row.get("pricing")):
                reason = "paid_endpoint"
            results.append(
                {
                    "model": model.id,
                    "role": model.role,
                    "provider": "openrouter",
                    "endpoint": model.tag,
                    "context": endpoint.get("context_length"),
                    "max_output": endpoint.get("max_completion_tokens"),
                    "tools": "tools" in endpoint.get("supported_parameters", []),
                    "status": endpoint.get("status"),
                    "free": zero_price(row.get("pricing")) and zero_price(endpoint.get("pricing")),
                    "zdr_listed": listed,
                    "zdr_enforced": private_ok,
                    "private_approval": verified,
                    "sources": [
                        "https://openrouter.ai/docs/guides/privacy/provider-logging",
                        "https://openrouter.ai/api/v1/endpoints/zdr",
                    ],
                    "training": "no" if listed and model.tag == "decart/fp4" else "unknown",
                    "content_retention": "zdr" if listed else "unknown",
                    "product_improvement": "yes" if model.tag.startswith("nvidia") else "unknown",
                    "policy_verified_at": (policy or {}).get("verified_at")
                    if verified
                    else POLICY_DATE.isoformat(),
                    "policy_stale": not verified and (datetime.now(UTC).date() - POLICY_DATE).days > 30,
                    "eligible": reason is None,
                    "reason": reason,
                }
            )
    except (OSError, KeyError, TypeError, ValueError, AttributeError) as exc:
        raise InvalidInputError("OpenRouter capability discovery unavailable") from exc
    return results + direct


def database(model: PiModel, state_dir: Path) -> Path:
    name = "coord.sqlite3" if model.provider is Provider.OPENROUTER else f"pi-{model.provider}.sqlite3"
    return state_dir.resolve() / "state" / name


def cooldown(model: PiModel, state_dir: Path) -> int | None:
    """Read persistent holds, including legacy unscoped cooldowns."""
    try:
        return _cooldown(model, state_dir)
    except sqlite3.Error as exc:
        raise InvalidInputError("quota_state_unavailable") from exc


def _cooldown(model: PiModel, state_dir: Path) -> int | None:
    now = time.time_ns() // 1_000_000
    until = 0
    for origin in Provider.OPENROUTER, Provider.GROQ, Provider.OPENCODE:
        path = (
            state_dir.resolve()
            / "state"
            / ("coord.sqlite3" if origin is Provider.OPENROUTER else f"pi-{origin}.sqlite3")
        )
        if not path.exists():
            continue
        with sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True) as db:
            tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if "pi_requests" not in tables:
                continue
            columns = {row[1] for row in db.execute("PRAGMA table_info(pi_requests)")}
            if "scope" in columns:
                scope = f"{model.id}@{model.tag}" if model.provider is origin else ""
                row = db.execute(
                    "SELECT max(cooldown) FROM pi_requests WHERE scope IS NULL OR scope=?", (scope,)
                ).fetchone()
            else:
                row = db.execute("SELECT max(cooldown) FROM pi_requests").fetchone()
            until = max(until, row[0] or 0)
            if model.provider is origin and {"started", "expires"} <= columns:
                daily, rpm = (100, 10) if origin is Provider.GROQ else (50, 20)
                rate = "SELECT started FROM pi_requests WHERE started > ? ORDER BY started DESC LIMIT ?"
                active = "SELECT expires FROM pi_requests WHERE expires > ? ORDER BY expires DESC LIMIT ?"
                for query, duration, count in ((rate, 86400000, daily), (rate, 60000, rpm), (active, 0, 2)):
                    times = db.execute(query, (now - duration, count)).fetchall()
                    if len(times) == count:
                        until = max(until, times[-1][0] + duration)
    return until if until > now else None


def _runtime(model: PiModel, config: LegionConfig, catalog: dict[str, Any], repo: Path | None) -> str | None:
    if (
        not config.pi_max_tokens < config.pi_context <= model.context
        or config.pi_max_tokens > model.max_output
    ):
        return "unsupported_config"
    if config.pi_auth == "pi" and model.provider is not Provider.OPENCODE:
        try:
            pi_runtime.executable("pi", repo)
        except InvalidInputError:
            return "pi_auth_unavailable"
    if model.provider is Provider.OPENCODE:
        try:
            client = pi_runtime.executable("opencode", repo)
            with tempfile.TemporaryDirectory() as home:
                result = subprocess.run(
                    [client, "--version"],
                    cwd=home,
                    env={"PATH": "/usr/bin:/bin", "HOME": home},
                    capture_output=True,
                    timeout=5,
                    check=True,
                )
            if result.stdout.strip() != b"opencode v2.6.7":
                return "unsupported_opencode"
        except (OSError, subprocess.SubprocessError, InvalidInputError):
            return "unsupported_opencode"
    elif catalog.get(model.provider, {}).get(model.id) != [model.context, model.max_output]:
        return "unsupported_sdk_model"
    return None


def inspect_models(
    privacy: Privacy,
    *,
    model_id: str | None = None,
    policy: dict[str, Any] | None = None,
    config: LegionConfig | None = None,
    offline: bool = False,
    repo: Path | None = None,
    state_dir: Path | None = None,
    kind: TaskKind = TaskKind.IMPLEMENTATION,
    author: Provider | None = None,
    author_model: str | None = None,
) -> list[dict[str, Any]]:
    config = config or LegionConfig(pi_private=policy or {})
    failure = None
    try:
        catalog = pi_runtime.probe(repo)
    except InvalidInputError as exc:
        failure = str(exc)
        catalog = {}
    rows = _catalog(privacy, model_id=model_id, config=config, offline=offline or failure is not None)
    for row in rows:
        model = resolve_model(row["model"])
        runtime = failure or _runtime(model, config, catalog, repo)
        grant = admission(model, privacy, config)
        role = assignment(model, kind, author, author_model)
        try:
            until = cooldown(model, state_dir) if state_dir else None
        except InvalidInputError:
            until = None
            row["reason"] = "quota_state_unavailable"
        reason = grant or role or runtime or row["reason"] or ("cooldown" if until else None)
        row.update(
            family=model.family,
            effort=model.effort,
            review_capable=model.review_capable and model.provider is not Provider.OPENCODE,
            catalog_reason=row["reason"] if model.provider is Provider.OPENROUTER else None,
            local_ready=runtime is None,
            runtime_reason=runtime,
            authorization_reason=grant,
            policy_block="banlist_conflict" if model.role == "legion_opencode_deepseek" else None,
            account_status="preflight_required" if not grant else "blocked",
            capacity="cooldown" if until else "unknown",
            retry_at_ms=until,
            eligible=reason is None,
            reason=reason,
        )
    return rows


def pi_auth(job_dir: Path, provider: str = "openrouter") -> str | None:
    """Use Pi's read-only auth command outside the repository. Keep its output in memory."""
    binary = shutil.which("pi")
    if not binary or not Path(binary).is_absolute():
        return None
    try:
        result = subprocess.run(
            [binary, "auth", "check", "--provider", provider, "--no-refresh", "--json", "--credentials"],
            cwd=job_dir,
            env={"HOME": str(Path.home()), "PATH": "/usr/bin:/bin"},
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=10,
            check=False,
        )
        if result.returncode:
            return None
        data = json.loads(result.stdout)
        key = data["credentials"]
        if (
            data["provider"] == provider
            and data["status"] == "ready"
            and isinstance(key, str)
            and key.strip()
        ):
            return key.strip()
    except (OSError, subprocess.TimeoutExpired, ValueError, TypeError, KeyError):
        return None
    return None


def prepare(
    *,
    config: LegionConfig,
    privacy: Privacy,
    model_id: str,
    cwd: Path,
    job_dir: Path,
    state_dir: Path,
    task: str,
    task_id: str,
    owned: Sequence[str],
    locked: Sequence[str],
    readable: Sequence[str],
    mode: str,
    gate: str | None,
    turns: int,
) -> tuple[dict[str, Any], str | None]:
    model = resolve_model(model_id)
    reason = admission(model, privacy, config)
    if reason:
        return {}, reason.split(":")[0]
    if not RUNNER.is_file() or not (SDK / "node_modules/@earendil-works/pi-agent-core").is_dir():
        return {}, "missing_sdk"
    if (
        len(task.encode()) > 65536
        or not config.pi_max_tokens < config.pi_context <= model.context
        or config.pi_max_tokens > model.max_output
    ):
        return {}, "unsupported_config"
    if mode == "review" and (owned or gate):
        return {}, "invalid_review_scope"
    paths = set(owned) | set(readable) | set(locked)
    if len(paths) > 128 or any(
        validate_repo_rel_path(path) != path or any(part.startswith(".") for part in path.split("/"))
        for path in paths
    ):
        return {}, "invalid_scope"
    tracked = set(_git(cwd, "ls-files", "-z").decode().split("\0"))
    if not set(readable).issubset(tracked) or not set(locked).issubset(tracked):
        return {}, "untracked_input"
    instructions = {"AGENTS.md"}
    for path in paths:
        instructions.update(str(parent / "AGENTS.md") for parent in Path(path).parents)
    # The explicit paths are the only allowed tool inputs. Reject undeclared
    # working-copy instructions rather than silently treating them as absent.
    if any((cwd / path).exists() and path not in tracked for path in instructions):
        return {}, "untracked_instructions"
    if instructions.intersection(owned):
        return {}, "protected_instructions"
    policy = endpoint_policy(model, config)
    if model.provider is Provider.OPENROUTER:
        try:
            if privacy is Privacy.PRIVATE and not strict_zdr(model, public_data("/endpoints/zdr")):
                return {}, "privacy_ineligible"
            error = eligibility(model, fetch_endpoint(model), Privacy.PUBLIC)
        except OSError as exc:
            return {}, "rate_limited" if str(exc) == "rate_limited" else "catalog_unavailable"
        except (KeyError, TypeError, ValueError, AttributeError):
            return {}, "catalog_unavailable"
        if error:
            return {}, error
    try:
        candidate = pi_review.inputs(cwd, sorted(paths & tracked), review=mode == "review")
        check_bounds(candidate, config, model)
    except (OSError, ValueError, InvalidInputError):
        return {}, "invalid_input"
    if cooldown(model, state_dir):
        return {}, "cooldown"
    if config.pi_auth == "pi" and model.provider is not Provider.OPENCODE:
        key = pi_auth(job_dir, model.provider.value)
        if not key:
            return {}, "pi_auth_unavailable"
    else:
        name = model.provider.value.upper() + "_API_KEY"
        key = load_secret_env(("LEGION_" + name, name))
    if not key:
        return {}, "missing_api_key"
    if model.provider is Provider.OPENCODE:
        turns = 1
    return {
        "private": privacy is Privacy.PRIVATE,
        "approvalExpiry": (
            (date.fromisoformat(policy["verified_at"]) + timedelta(days=31)).isoformat()
            if privacy is Privacy.PRIVATE
            else None
        ),
        "model": asdict(model),
        "opencode": shutil.which("opencode") if model.provider is Provider.OPENCODE else None,
        "task": task,
        "taskId": task_id,
        "key": key,
        "owned": list(owned),
        "readable": sorted(paths),
        "instructions": sorted(instructions & tracked),
        "gate": gate,
        "turns": turns,
        "context": config.pi_context,
        "maxTokens": config.pi_max_tokens,
        "report": str(job_dir / "report.txt"),
        "db": str(database(model, state_dir)),
    }, None


def select(request: RouteRequest, config: LegionConfig, state: Path) -> PiModel:
    if request.privacy is None or not request.pi_model:
        raise InvalidInputError("missing Pi authorization")
    repo = Path(request.repo) if request.repo else None
    auto = request.pi_model == "auto"
    if auto:
        if request.privacy is Privacy.PRIVATE and not any(
            admission(m, request.privacy, config) is None for m in MODELS + DIRECT_MODELS
        ):
            raise NoEligibleProviderError("privacy_ineligible: no current private approval")
        if not request.pi_roles:
            raise NoEligibleProviderError("auto requires explicit --allow-role grants")
        choices = [resolve_model(role) for role in request.pi_roles]
        if any(m.role not in request.pi_roles or m.role == "legion_pi_particle" for m in choices):
            raise InvalidInputError("invalid auto role")
    else:
        if request.pi_roles:
            raise InvalidInputError("--allow-role requires auto")
        choices = [resolve_model(request.pi_model)]
    reasons = []
    for model in choices:
        error = assignment(model, request.kind, request.author_provider, request.author_model)
        error = error or admission(model, request.privacy, config)
        if not error:
            until = cooldown(model, state)
            if until:
                error = f"cooldown: retry_at_ms={until}"
        if not error:
            rows = inspect_models(
                request.privacy,
                model_id=model.id,
                config=config,
                repo=repo,
                state_dir=state,
                kind=request.kind,
                author=request.author_provider,
                author_model=request.author_model,
            )
            error = rows[0]["reason"]
        if not error:
            return model
        reasons.append(f"{model.role}: {error}")
    raise NoEligibleProviderError("; ".join(reasons))


def binding(request: RouteRequest, model: PiModel, config: LegionConfig) -> str:
    review = request.kind is TaskKind.CODE_REVIEW
    if review and (not request.repo or not request.pi_task_digest):
        raise InvalidInputError("Pi review requires --repo, --read and --task-file")
    if request.pi_excerpts and not review:
        raise InvalidInputError("excerpts require a public code review")
    if request.pi_reads and not request.repo:
        raise InvalidInputError("Pi inputs require --repo")
    candidate = None
    if request.repo:
        candidate = pi_review.inputs(Path(request.repo), request.pi_reads, review=review)
        check_bounds(candidate, config, model)
        if request.pi_excerpts:
            if not review or request.privacy is not Privacy.PUBLIC:
                raise InvalidInputError("excerpt requires a public code review")
            pi_review.verify_excerpts(Path(request.repo), candidate, request.pi_excerpts)
    payload = {
        "excerpts": sorted(request.pi_excerpts),
        "retry_of": request.pi_retry_of,
        "pivot": request.pi_pivot,
        "candidate": candidate,
        "digest": pi_review.digest(pi_review.canonical(candidate).encode()),
        "author": request.author_provider,
        "author_model": request.author_model,
        "kind": request.kind,
        "tier": request.assurance_tier,
        "privacy": request.privacy,
        "repo": request.repo,
        "task": request.pi_task_digest,
        "role": model.role,
        "effort": model.effort,
        "provider": model.provider,
        "model": model.id,
        "endpoint": model.tag,
        "policy": pi_review.digest(
            pi_review.canonical(
                {
                    "revision": POLICY_DATE.isoformat(),
                    "auth": config.pi_auth,
                    "agreement": endpoint_policy(model, config),
                    "context": config.pi_context,
                    "max_tokens": config.pi_max_tokens,
                }
            ).encode()
        ),
    }
    return pi_review.canonical(payload)


def check_bounds(candidate: dict[str, Any], config: LegionConfig, model: PiModel) -> None:
    size = sum(file["bytes"] for file in candidate["files"].values())
    limit = config.pi_context - config.pi_max_tokens
    if model.provider is Provider.GROQ:
        limit = min(limit, 8000 - min(1024, config.pi_max_tokens))
    if model.provider is Provider.OPENCODE:
        limit = min(limit, 65536)
    if size >= limit:
        raise InvalidInputError("context_overflow")


def verify_dispatch(
    record: DispatchRecord,
    config: LegionConfig,
    repo: Path,
    task: str,
    reads: Sequence[str],
    state: Path,
    now: datetime,
) -> dict[str, Any]:
    model = resolve_model(record.model)
    if not record.pi_binding or not timedelta(0) <= now - record.created_at_utc <= timedelta(minutes=15):
        raise ExecPolicyError("missing or stale Pi binding")
    previous: dict[str, Any] = json.loads(record.pi_binding)
    if previous.get("role") != record.role or previous.get("provider") != record.provider:
        raise ExecPolicyError("Pi role or provider mismatch")
    error = assignment(model, record.kind, record.author_provider, previous["author_model"])
    if error:
        raise ExecPolicyError(error)
    if record.effort != model.effort or record.model != model.id:
        raise ExecPolicyError("Pi model or effort mismatch")
    request = RouteRequest(
        record.campaign_id,
        record.task_id,
        record.attempt_id,
        record.kind,
        Sensitivity.NONSENSITIVE,
        assurance_tier=AssuranceTier(previous["tier"]),
        author_provider=record.author_provider,
        author_model=previous["author_model"],
        pi_model=model.id,
        privacy=record.privacy,
        pi_retry_of=previous["retry_of"],
        pi_excerpts=tuple(previous["excerpts"]),
        pi_pivot=previous["pivot"],
        repo=record.repo,
        pi_reads=tuple(reads) if previous["candidate"] else (),
        pi_task_digest=pi_review.digest(task.strip().encode()) if previous["task"] else None,
    )
    if binding(request, model, config) != record.pi_binding:
        raise ExecPolicyError("Pi assignment or candidate changed")
    if not RUNNER.is_file():
        raise ExecPolicyError("missing_sdk")
    if record.repo and Path(record.repo).resolve() != repo.resolve():
        raise ExecPolicyError("Pi repository mismatch")
    pi_runtime.executable("node", repo)
    if config.pi_auth == "pi" and model.provider is not Provider.OPENCODE:
        pi_runtime.executable("pi", repo)
    if model.provider is Provider.OPENCODE:
        pi_runtime.executable("opencode", repo)
    select(request, config, state)
    return previous
