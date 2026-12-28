"""Pi endpoint admission and discovery. Only public metadata is fetched here."""

import http.client
import json
import shutil
import subprocess
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

from legion.config import LegionConfig, load_secret_env
from legion.domain.errors import InvalidInputError
from legion.domain.models import Privacy, Provider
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
    if privacy not in {Privacy.PUBLIC, Privacy.PRIVATE}:
        return "privacy_ineligible"
    if privacy is Privacy.PRIVATE and not approved(model, policy):
        return "privacy_ineligible: endpoint lacks current approval"
    if model.provider is not Provider.OPENROUTER:
        if policy.get("free_only") is not True:
            return "no_free_endpoint: free account confirmation required"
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


def inspect_models(
    privacy: Privacy,
    *,
    model_id: str | None = None,
    policy: dict[str, Any] | None = None,
    config: LegionConfig | None = None,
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
        catalog = _records(public_data("/models"))
        zdr = _records(public_data("/endpoints/zdr"))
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
            if not reason and not zero_price(row.get("pricing")):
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
        if not selected and any(row["eligible"] for row in direct):
            return direct
        raise InvalidInputError("OpenRouter capability discovery unavailable") from exc
    return results + direct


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
        "db": str(
            state_dir.resolve()
            / "state"
            / ("coord.sqlite3" if model.provider is Provider.OPENROUTER else f"pi-{model.provider}.sqlite3")
        ),
    }, None
