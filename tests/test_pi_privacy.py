from datetime import UTC, datetime, timedelta

import pytest

from legion.config import load_config
from legion.domain.errors import InvalidInputError, NoEligibleProviderError
from legion.domain.models import Privacy, RouteRequest, Sensitivity, SystemClock, TaskKind
from legion.service import LegionService
from legion.worker import pi_policy

GLM = pi_policy.MODELS[-1]


def approval():
    return {
        "verified_at": datetime.now(UTC).date().isoformat(),
        "source": "https://example.com/agreement",
        "model": GLM.id,
        "endpoint": GLM.tag,
        "no_training": True,
        "no_improvement": True,
        "zdr_only": True,
        "no_logging": True,
        "no_byok": True,
        "accept_legal_exceptions": True,
    }


def test_private_needs_fresh_endpoint_agreement():
    assert pi_policy.approved(GLM, approval())
    for field in approval():
        assert not pi_policy.approved(GLM, approval() | {field: None})
    for days in (-31, 1):
        date = (datetime.now(UTC) + timedelta(days=days)).date()
        assert not pi_policy.approved(GLM, approval() | {"verified_at": date.isoformat()})
    assert not pi_policy.approved(pi_policy.MODELS[2], approval())


def test_strict_zdr_join():
    row = {
        "model_id": GLM.id,
        "tag": GLM.tag,
        "status": 0,
        "supports_implicit_caching": False,
        "safety_retention": False,
        "pricing": {"prompt": "0", "completion": "0"},
        "context_length": GLM.context,
        "max_completion_tokens": GLM.max_output,
        "supported_parameters": [
            "tools",
            "max_tokens",
            "temperature",
            "top_p",
            "reasoning",
            "reasoning_effort",
        ],
    }
    assert pi_policy.strict_zdr(GLM, [row])
    for key in row:
        assert not pi_policy.strict_zdr(GLM, [row | {key: None}])
    assert not pi_policy.strict_zdr(GLM, [row | {"tag": "decart"}])
    assert not pi_policy.strict_zdr(GLM, [row | {"safety_retention": True}])
    assert not pi_policy.strict_zdr(GLM, [row | {"supports_implicit_caching": True}])


def test_inheritance_before_discovery(tmp_path, monkeypatch):
    config = tmp_path / "config.toml"
    config.write_text(
        f'[privacy.workspaces]\n"{tmp_path}" = "private"\n[privacy.repositories]\n"{tmp_path}" = "public"\n'
    )
    service = LegionService(config=load_config(config), state_dir=tmp_path, clock=SystemClock())
    monkeypatch.setattr(pi_policy, "public_data", lambda _: pytest.fail("network"))
    parent = service.route(RouteRequest("p", "t", "a", TaskKind.IMPLEMENTATION, Sensitivity.LOCAL_ONLY))
    assert parent.dispatch_id
    for constraints in ({"parent_dispatch_id": parent.dispatch_id}, {"repo": str(tmp_path / "sub")}):
        with pytest.raises(NoEligibleProviderError, match="privacy_ineligible"):
            service.route(
                RouteRequest(
                    "p",
                    "t2",
                    "a",
                    TaskKind.IMPLEMENTATION,
                    Sensitivity.NONSENSITIVE,
                    pi_model="auto",
                    pi_roles=(GLM.role,),
                    privacy=Privacy.PUBLIC,
                    **constraints,
                )
            )


@pytest.mark.parametrize("rows", [[], [None], [42], ["bad"], None])
def test_private_never_reads_credentials_without_zdr(tmp_path, monkeypatch, rows):
    from legion.config import LegionConfig

    monkeypatch.setattr(pi_policy, "public_data", lambda _: rows)
    monkeypatch.setattr(pi_policy, "load_secret_env", lambda _: pytest.fail("credential access"))
    monkeypatch.setattr(pi_policy, "_git", lambda *_: b"")
    runner = tmp_path / "runner.mjs"
    runner.touch()
    (tmp_path / "node_modules/@earendil-works/pi-agent-core").mkdir(parents=True)
    monkeypatch.setattr(pi_policy, "RUNNER", runner)
    monkeypatch.setattr(pi_policy, "SDK", tmp_path)
    options, error = pi_policy.prepare(
        config=LegionConfig(pi_private=approval()),
        privacy=Privacy.PRIVATE,
        model_id=GLM.id,
        cwd=tmp_path,
        job_dir=tmp_path,
        state_dir=tmp_path,
        task="fixture",
        task_id="a",
        owned=[],
        locked=[],
        readable=[],
        mode="review",
        gate=None,
        turns=1,
    )
    assert options == {}
    assert error == "privacy_ineligible"


def test_previous_attempt_and_local_discovery_do_not_relax(tmp_path, monkeypatch):
    service = LegionService(config=load_config(), state_dir=tmp_path, clock=SystemClock())
    monkeypatch.setattr(pi_policy, "public_data", lambda _: pytest.fail("network"))
    service.route(RouteRequest("p", "t", "a", TaskKind.IMPLEMENTATION, Sensitivity.LOCAL_ONLY))
    with pytest.raises(NoEligibleProviderError, match="privacy_ineligible"):
        service.route(
            RouteRequest(
                "p",
                "t",
                "b",
                TaskKind.IMPLEMENTATION,
                Sensitivity.NONSENSITIVE,
                pi_model="auto",
                pi_roles=(GLM.role,),
                privacy=Privacy.PUBLIC,
            )
        )
    with pytest.raises(InvalidInputError, match="privacy_ineligible"):
        pi_policy.inspect_models(Privacy.LOCAL_ONLY)


@pytest.mark.parametrize("rows", [[None], [42], ["bad"], None, {"data": []}])
def test_malformed_zdr_stops_discovery_before_credentials(monkeypatch, rows):
    monkeypatch.setattr(pi_policy, "public_data", lambda path: rows if path == "/endpoints/zdr" else [])
    monkeypatch.setattr(pi_policy, "load_secret_env", lambda _: pytest.fail("credential access"))
    with pytest.raises(InvalidInputError, match="capability discovery"):
        pi_policy.inspect_models(Privacy.PRIVATE, policy=approval())


def test_malformed_feed_blocks_auto_route_before_dispatch(tmp_path, monkeypatch):
    monkeypatch.setattr(pi_policy, "public_data", lambda path: [None] if path == "/endpoints/zdr" else [])
    monkeypatch.setattr(pi_policy, "load_secret_env", lambda _: pytest.fail("credential access"))
    svc = LegionService(config=load_config(), state_dir=tmp_path, clock=SystemClock())
    with pytest.raises(InvalidInputError, match="capability discovery"):
        svc.route(
            RouteRequest(
                "p",
                "t",
                "a",
                TaskKind.IMPLEMENTATION,
                Sensitivity.NONSENSITIVE,
                pi_model="auto",
                pi_roles=(GLM.role,),
                privacy=Privacy.PUBLIC,
            )
        )
