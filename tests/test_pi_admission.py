"""Offline admission, replay and provenance checks."""

import json
import sqlite3
import subprocess
from dataclasses import replace

import pytest

from legion.config import LegionConfig
from legion.domain.errors import ExecPolicyError, InvalidInputError, NoEligibleProviderError
from legion.domain.models import Privacy, Provider, RouteRequest, Sensitivity, SystemClock, TaskKind
from legion.service import LegionService
from legion.worker import pi_policy, pi_qualification, pi_review, pi_runtime

GLM = pi_policy.MODELS[-1]


def commit(repo):
    for args in (
        ["add", "."],
        ["-c", "user.name=Fixture", "-c", "user.email=fixture@example.org", "commit", "-qm", "base"],
    ):
        subprocess.run(["git", *args], cwd=repo, check=True)


@pytest.fixture
def review(tmp_path, pi_catalog):
    repo = tmp_path / "fixture"
    repo.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    (repo / "a.py").write_text("x = 1\n")
    (repo / ".gitignore").write_text("ignored.txt\n")
    (repo / "ignored.txt").write_text("local only\n")
    commit(repo)
    request = RouteRequest(
        "demo",
        "review",
        "1",
        TaskKind.CODE_REVIEW,
        Sensitivity.NONSENSITIVE,
        author_provider=Provider.OPENAI,
        pi_model=GLM.role,
        privacy=Privacy.PUBLIC,
        repo=str(repo),
        pi_reads=("a.py",),
        pi_task_digest=pi_review.digest(b"Review."),
    )
    svc = LegionService(state_dir=tmp_path / "state", config=LegionConfig(), clock=SystemClock())
    return svc, request, repo


def test_missing_sdk_before_dispatch(review, monkeypatch, tmp_path):
    svc, request, _ = review
    monkeypatch.setattr(pi_runtime, "SDK", tmp_path)
    monkeypatch.setattr(pi_runtime, "probe", lambda repo: pi_runtime._verify_tree())
    with pytest.raises(NoEligibleProviderError, match="missing_sdk"):
        svc.route(request)
    with sqlite3.connect(tmp_path / "state/state/coord.sqlite3") as db:
        assert db.execute("SELECT count(*) FROM dispatches").fetchone() == (0,)


def test_offline_discovery_does_not_fetch(review, monkeypatch):
    monkeypatch.setattr(pi_policy, "public_data", lambda _: pytest.fail("network"))
    rows = pi_policy.inspect_models(
        Privacy.PUBLIC, offline=True, kind=TaskKind.CODE_REVIEW, author=Provider.OPENAI
    )
    assert len(rows) == 8
    assert not any(row["eligible"] for row in rows)
    assert {r["role"] for r in rows if r["reason"] == "catalog_unchecked"} == {
        GLM.role,
        pi_policy.MODELS[0].role,
        pi_policy.MODELS[1].role,
    }


def test_outage_and_explicit_alternatives(review, monkeypatch):
    svc, request, _ = review
    origin = pi_policy.fetch_endpoint

    def unavailable(model):
        return origin(model) | {"status": -5} if model == GLM else origin(model)

    monkeypatch.setattr(pi_policy, "fetch_endpoint", unavailable)
    with pytest.raises(NoEligibleProviderError, match="unavailable"):
        svc.route(request)
    with pytest.raises(NoEligibleProviderError, match="allow-role"):
        svc.route(replace(request, pi_model="auto"))
    with pytest.raises(NoEligibleProviderError, match="role_not_review_capable"):
        svc.route(replace(request, pi_model="auto", pi_roles=(GLM.role, pi_policy.MODELS[2].role)))
    decision = svc.route(replace(request, pi_model="auto", pi_roles=(GLM.role, pi_policy.MODELS[0].role)))
    assert decision.selected.model == pi_policy.MODELS[0].id


def test_changed_catalog_and_binding_fail_before_claim(review, monkeypatch):
    svc, request, repo = review
    did = svc.route(request).dispatch_id

    def run():
        svc.run_worker_dispatch(
            provider="pi", repo_root=repo, mode="review", task="Review.", dispatch_id=did, read_paths=["a.py"]
        )

    origin = pi_policy.fetch_endpoint
    monkeypatch.setattr(
        pi_policy, "fetch_endpoint", lambda m: origin(m) | {"pricing": {"prompt": "1", "completion": "0"}}
    )
    with pytest.raises(NoEligibleProviderError, match="paid_endpoint"):
        run()
    monkeypatch.setattr(pi_policy, "fetch_endpoint", origin)
    (repo / "a.py").write_text("x = 2\n")
    commit(repo)
    with pytest.raises(ExecPolicyError, match="candidate changed"):
        run()
    assert svc.get_dispatch(dispatch_id=did).state == "pending"


def test_inputs_and_roles(review):
    svc, request, repo = review
    with pytest.raises(InvalidInputError, match="untracked_input"):
        svc.route(replace(request, pi_reads=("ignored.txt",)))
    for model in pi_policy.MODELS[2:4]:
        with pytest.raises(NoEligibleProviderError, match="role_not_review_capable"):
            svc.route(replace(request, pi_model=model.role))
    with pytest.raises(NoEligibleProviderError, match="adversarial"):
        svc.route(replace(request, kind=TaskKind.ADVERSARIAL_REVIEW))
    with pytest.raises(NoEligibleProviderError, match="author model"):
        svc.route(replace(request, author_provider=Provider.GROQ))
    (repo / "a.py").write_bytes(b"a" * 32769)
    commit(repo)
    with pytest.raises(InvalidInputError, match="oversize_input"):
        svc.route(request)


def test_budget_and_pivot(review, tmp_path):
    svc, request, _ = review

    def fail(dispatch):
        with sqlite3.connect(tmp_path / "state/state/coord.sqlite3") as db:
            db.execute(
                "UPDATE dispatches SET state='failed', finished_at_utc=created_at_utc WHERE dispatch_id=?",
                (dispatch,),
            )

    first = svc.route(request).dispatch_id
    second = replace(request, attempt_id="2", pi_retry_of=first, pi_model=pi_policy.MODELS[0].role)
    with pytest.raises(ExecPolicyError, match="unresolved"):
        svc.route(second)
    fail(first)
    with pytest.raises(ExecPolicyError, match="changed"):
        svc.route(replace(second, author_provider=Provider.PRIME))
    other = svc.route(second).dispatch_id
    fail(other)
    final = replace(request, attempt_id="3", pi_retry_of=other)
    with pytest.raises(ExecPolicyError, match="Two strikes"):
        svc.route(final)
    binding = json.loads(svc.get_dispatch(dispatch_id=first).pi_binding)
    approval = {
        "campaign": request.campaign_id,
        "task": request.task_id,
        "prior": [first, other],
        "role": GLM.role,
        "candidate": binding["digest"],
        "approved_by": "legion_architect",
        "adr": "ADR-01",
    }
    last = svc.route(replace(final, pi_pivot=approval)).dispatch_id
    fail(last)
    with pytest.raises(ExecPolicyError, match="exhausted"):
        svc.route(replace(final, attempt_id="4", pi_retry_of=last))


def test_cooldown_blocks_alternatives_before_route(review, tmp_path):
    svc, request, _ = review
    (tmp_path / "state/state").mkdir(parents=True)
    with sqlite3.connect(tmp_path / "state/state/coord.sqlite3") as db:
        db.execute("CREATE TABLE pi_requests(cooldown INTEGER, scope TEXT)")
        db.execute("INSERT INTO pi_requests VALUES(4102444800000,NULL)")
    for model in (GLM, pi_policy.MODELS[0]):
        with pytest.raises(NoEligibleProviderError, match="retry_at_ms=4102444800000"):
            svc.route(replace(request, pi_model=model.role))


def test_qualification_controls():
    data = {
        "model": GLM.id,
        "endpoint": GLM.tag,
        "effort": GLM.effort,
        "suite_digest": pi_review.digest(pi_review.canonical(pi_qualification.suite()).encode()),
        "answers": {
            key: {"label": label, "line": 2, "reason": "fixture"}
            for key, (_, label) in pi_qualification.CASES.items()
        },
    }
    result = pi_qualification.score(data)
    assert result["screen_pass"]
    assert not result["authorized"]
    data["answers"]["c02"]["label"] = "clean"
    data["answers"]["c10"]["label"] = "source"
    result = pi_qualification.score(data)
    assert result["detected"] == 4
    assert result["false_positives"] == 1
    assert not result["screen_pass"]
    del data["answers"]["c01"]
    with pytest.raises(InvalidInputError, match="incomplete"):
        pi_qualification.score(data)


@pytest.mark.parametrize(
    "body", ["", "{}", '{"verdict":"APPROVE"}', '{"verdict":"APPROVE","verdict":"APPROVE"}']
)
def test_invalid_reports(review, tmp_path, body):
    svc, request, _ = review
    did = svc.route(request).dispatch_id
    binding = json.loads(svc.get_dispatch(dispatch_id=did).pi_binding)
    report = tmp_path / "pending"
    report.write_text(body)
    with pytest.raises(ValueError, match=r"Expecting value|invalid review|duplicate key"):
        pi_review.validate_report(report, binding, did, {"inspected": ["a.py"]})


def test_public_excerpt_with_provenance(review):
    svc, request, repo = review
    data = {
        "source": "https://example.org/article",
        "source_sha256": pi_review.digest(b"proof"),
        "first_line": 3,
        "last_line": 4,
        "excerpt": "One\nTwo",
        "approval": "public-fixture",
    }
    file = repo / "excerpt.json"
    file.write_text(json.dumps(data))
    commit(repo)
    req = replace(request, pi_reads=("excerpt.json",), pi_excerpts=("excerpt.json",))
    dispatch = svc.route(req)
    binding = json.loads(svc.get_dispatch(dispatch_id=dispatch.dispatch_id).pi_binding)
    assert binding["excerpts"] == ["excerpt.json"]
    file.write_text(json.dumps(data | {"last_line": 5}))
    commit(repo)
    with pytest.raises(InvalidInputError, match="invalid_excerpt"):
        svc.route(replace(req, attempt_id="2"))


def test_untrusted_workspace_node(review, monkeypatch):
    _, _, repo = review
    binary = repo / "node"
    binary.write_text("exit 0")
    binary.chmod(0o755)
    monkeypatch.setenv("PATH", str(repo))
    with pytest.raises(InvalidInputError, match="workspace_node"):
        pi_runtime.executable("node", repo)


def test_wrong_effort_and_stale_binding(review, tmp_path):
    svc, request, repo = review
    did = svc.route(request).dispatch_id

    def run():
        svc.run_worker_dispatch(
            provider="pi", repo_root=repo, mode="review", task="Review.", dispatch_id=did, read_paths=["a.py"]
        )

    with sqlite3.connect(tmp_path / "state/state/coord.sqlite3") as db:
        db.execute("UPDATE dispatches SET effort='medium'")
    with pytest.raises(ExecPolicyError, match="effort"):
        run()
    with sqlite3.connect(tmp_path / "state/state/coord.sqlite3") as db:
        db.execute("UPDATE dispatches SET effort='low', created_at_utc='2000-01-01T00:00:00Z'")
    with pytest.raises(ExecPolicyError, match="stale"):
        run()
    assert svc.get_dispatch(dispatch_id=did).state == "pending"


def test_public_policy_expiry(review, monkeypatch):
    from datetime import date

    svc, request, _ = review
    monkeypatch.setattr(pi_policy, "POLICY_DATE", date(2000, 1, 1))
    with pytest.raises(NoEligibleProviderError, match="stale_role_policy"):
        svc.route(request)


def test_manual_verdict_and_one_use(review, tmp_path):
    svc, request, repo = review
    did = svc.route(request).dispatch_id
    with pytest.raises(InvalidInputError, match="manual verdict"):
        svc.run_worker_dispatch(
            provider="pi",
            repo_root=repo,
            mode="review",
            task="Review.",
            dispatch_id=did,
            read_paths=["a.py"],
            on_zero="accept",
        )
    assert svc.get_dispatch(dispatch_id=did).state == "pending"
    with sqlite3.connect(tmp_path / "state/state/coord.sqlite3") as db:
        db.execute("UPDATE dispatches SET state='running'")
    with pytest.raises(ExecPolicyError, match="running"):
        svc.run_worker_dispatch(
            provider="pi", repo_root=repo, mode="review", task="Review.", dispatch_id=did, read_paths=["a.py"]
        )
