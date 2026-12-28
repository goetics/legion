"""Direct accounts must be independently authorized, even with a valid OpenRouter policy."""

from datetime import UTC, datetime

import pytest

from legion.config import LegionConfig
from legion.domain.errors import InvalidInputError, NoEligibleProviderError
from legion.domain.models import Privacy, RouteRequest, Sensitivity, SystemClock, TaskKind
from legion.service import LegionService
from legion.worker import pi_policy


@pytest.mark.parametrize("model", pi_policy.DIRECT_MODELS)
def test_direct_route_is_bound_to_one_account(model, tmp_path, monkeypatch, pi_catalog):
    monkeypatch.setattr(
        pi_policy.shutil, "which", lambda name: "/usr/bin/fixture" if name == "opencode" else "/usr/bin/node"
    )
    monkeypatch.setattr(
        pi_policy.subprocess,
        "run",
        lambda *args, **kwargs: type("Version", (), {"stdout": b"opencode v2.6.7"})(),
    )
    monkeypatch.setattr(pi_policy, "public_data", lambda _: pytest.fail("unexpected discovery"))
    monkeypatch.setattr(pi_policy, "load_secret_env", lambda _: pytest.fail("unexpected credentials"))
    policy = {
        "model": model.id,
        "endpoint": model.tag,
        "source": "https://example.org/fixture",
        "verified_at": datetime.now(UTC).date().isoformat(),
        "free_only": True,
        "no_training": True,
        "no_improvement": True,
        "zdr_only": True,
        "no_logging": True,
        "no_byok": True,
        "accept_legal_exceptions": True,
    }

    def service(grant):
        config = LegionConfig(**{f"pi_{model.provider.value}": grant})
        return LegionService(config=config, clock=SystemClock(), state_dir=tmp_path)

    def request(**kwargs):
        return RouteRequest(
            "campaign",
            "task",
            "attempt",
            TaskKind.IMPLEMENTATION,
            Sensitivity.NONSENSITIVE,
            pi_model=model.role,
            **kwargs,
        )

    for changed in (
        {"free_only": False},
        {"model": "other"},
        {"zdr_only": False},
        {"verified_at": "2000-01-01"},
    ):
        with pytest.raises(NoEligibleProviderError):
            service(policy | changed).route(request(privacy=Privacy.PRIVATE))
    for level in (Privacy.RESTRICTED, Privacy.LOCAL_ONLY):
        with pytest.raises(NoEligibleProviderError):
            service(policy).route(request(privacy=level))
    with pytest.raises(NoEligibleProviderError, match="no_free_endpoint"):
        service({}).route(request(privacy=Privacy.PUBLIC))
    svc = service(policy)
    if model.role == "legion_opencode_deepseek":
        with pytest.raises(NoEligibleProviderError, match="banlist_conflict"):
            svc.route(request())
        return
    decision = svc.route(request())
    assert decision.selected
    assert decision.selected.provider == model.provider
    assert decision.selected.model == model.id
    assert decision.dispatch_id
    assert decision.lease_id is None
    with pytest.raises(InvalidInputError):
        svc.run_worker_dispatch(
            dispatch_id=decision.dispatch_id,
            repo_root=tmp_path,
            provider="pi",
            mode="implement",
            model=pi_policy.MODELS[0].id,
            task="fixture",
        )
    with pytest.raises(InvalidInputError):
        svc.exec_dispatch(dispatch_id=decision.dispatch_id, cmd=["pi-runner"])


def test_direct_private_review_requires_an_independent_author(tmp_path):
    model = pi_policy.DIRECT_MODELS[0]
    svc = LegionService(config=LegionConfig(), state_dir=tmp_path, clock=SystemClock())
    with pytest.raises(NoEligibleProviderError, match="independent author"):
        svc.route(
            RouteRequest(
                "c",
                "t",
                "a",
                TaskKind.CODE_REVIEW,
                Sensitivity.NONSENSITIVE,
                pi_model=model.role,
                author_provider=model.provider,
                privacy=Privacy.PRIVATE,
            )
        )
