"""Tests for model taxonomy, positive approval, operating profiles, install, authorization, and shims."""

from __future__ import annotations

import builtins
import json
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from legion.authorization import (
    authorize_exceptional_egress,
    reclassify_sensitivity,
    revoke_egress_authorization,
    verify_egress_authorization,
)
from legion.cli.main import main
from legion.config import (
    AdapterConfig,
    ApprovalsConfig,
    LegionConfig,
    OperatingProfile,
    ProfileConcessions,
    ProfilePreferences,
    ProfileRestrictions,
    load_config,
)
from legion.domain.errors import ConfigError, ExecPolicyError, InvalidInputError
from legion.domain.models import AssuranceTier, DispatchState, Provider, RouteRequest, Sensitivity, TaskKind
from legion.domain.taxonomy import (
    DeploymentSpec,
    ReviewDisposition,
    evaluate_review_independence,
    ordered_variants_for_failover,
    resolve_canonical_model,
)
from legion.install import run_doctor, run_install, set_adapter_enabled
from legion.routing.policy import check_adapter_and_model_policy, select_model_in_family
from legion.service import LegionService
from legion.shims import apply_proposed_shim, export_failure_report_markdown, summarize_failures
from legion.worker.adapters import build_worker_command, build_worker_prompt
from legion.worker.capabilities import load_active_shims, resolve_effective_effort
from legion.worker.diagnostics import FailureClass, append_failure_event, classify_worker_failure


def test_provenance_six_pair_truth_table_and_anti_spoofing() -> None:
    intellect = resolve_canonical_model("intellect-4")
    deepseek = resolve_canonical_model("deepseek-v4.1-flash-1214")
    nemotron = resolve_canonical_model("nemotron-3-nano-30b-a3b")
    gpt_sol = resolve_canonical_model("gpt-6.2-sol")
    gpt_terra = resolve_canonical_model("gpt-6.1-terra")
    opus = resolve_canonical_model("claude-opus-5.6")
    sonnet = resolve_canonical_model("claude-sonnet-5.6")
    assert all(x is not None for x in (intellect, deepseek, nemotron, gpt_sol, gpt_terra, opus, sonnet))
    assert intellect is not None
    assert deepseek is not None
    assert nemotron is not None
    assert gpt_sol is not None
    assert gpt_terra is not None
    assert opus is not None
    assert sonnet is not None

    # 1. INTELLECT-4 vs DeepSeek V4 Flash -> cross-family YES, shared lineage -> BLOCKED.
    v1 = evaluate_review_independence(
        intellect, deepseek, kind=TaskKind.ADVERSARIAL_REVIEW, assurance_tier=AssuranceTier.HIGH_ASSURANCE
    )
    assert v1.comparison.family == "different"
    assert v1.comparison.lineage == "same"
    assert not v1.effective_required_met
    assert "REVIEW_LINEAGE_SHARED" in v1.rejection_reasons

    # 2. INTELLECT-4 vs Nemotron 3 Nano -> verified cross-lineage PASS.
    v2 = evaluate_review_independence(
        intellect, nemotron, kind=TaskKind.ADVERSARIAL_REVIEW, assurance_tier=AssuranceTier.HIGH_ASSURANCE
    )
    assert v2.comparison.lineage == "different"
    assert v2.raw_required_met
    assert v2.preferred_met
    assert v2.disposition is ReviewDisposition.COMPLIANT_INDEPENDENT

    # 3. INTELLECT-4 vs GPT Sol -> cross-family PASS, lineage UNKNOWN (not proven different).
    v3 = evaluate_review_independence(
        intellect, gpt_sol, kind=TaskKind.ADVERSARIAL_REVIEW, assurance_tier=AssuranceTier.HIGH_ASSURANCE
    )
    assert v3.comparison.family == "different"
    assert v3.comparison.lineage == "unknown"
    assert v3.raw_required_met
    assert not v3.preferred_met

    # 4. GPT Sol vs GPT Terra -> same family FAIL; narrow allow_same_family_review grants AUTHORIZED_EXCEPTION
    # without rewriting factual comparison.family == "same".
    v4 = evaluate_review_independence(
        gpt_sol, gpt_terra, kind=TaskKind.ADVERSARIAL_REVIEW, assurance_tier=AssuranceTier.HIGH_ASSURANCE
    )
    assert not v4.effective_required_met
    v4_exc = evaluate_review_independence(
        gpt_sol,
        gpt_terra,
        kind=TaskKind.ADVERSARIAL_REVIEW,
        assurance_tier=AssuranceTier.HIGH_ASSURANCE,
        allow_same_family=True,
    )
    assert v4_exc.comparison.family == "same"
    assert not v4_exc.raw_required_met
    assert v4_exc.effective_required_met
    assert v4_exc.disposition is ReviewDisposition.AUTHORIZED_EXCEPTION

    # 5. Claude Opus vs Claude Sonnet -> same family FAIL.
    v5 = evaluate_review_independence(
        opus, sonnet, kind=TaskKind.ADVERSARIAL_REVIEW, assurance_tier=AssuranceTier.HIGH_ASSURANCE
    )
    assert not v5.effective_required_met

    # 6. Nemotron local vs Nemotron OpenRouter -> different provider, SAME model/lineage -> anti-spoof FAIL.
    v6 = evaluate_review_independence(
        nemotron,
        nemotron,
        kind=TaskKind.ADVERSARIAL_REVIEW,
        assurance_tier=AssuranceTier.HIGH_ASSURANCE,
        author_provider="local",
        reviewer_provider="openrouter",
        allow_same_family=True,
    )
    assert v6.comparison.provider == "different"
    assert v6.comparison.model == "same"
    assert not v6.effective_required_met
    assert "REVIEW_LINEAGE_SHARED" in v6.rejection_reasons

    # 7. Legacy provider-only author (author=None) -> preserves unknown identity, does not grant unverified independence.
    v7 = evaluate_review_independence(
        None,
        gpt_sol,
        kind=TaskKind.ADVERSARIAL_REVIEW,
        assurance_tier=AssuranceTier.HIGH_ASSURANCE,
        author_provider="openrouter",
        reviewer_provider="openai",
    )
    assert v7.comparison.family == "unknown"
    assert v7.comparison.lineage == "unknown"
    assert not v7.effective_required_met
    assert "REVIEW_IDENTITY_UNKNOWN" in v7.rejection_reasons


def test_positive_approval_deployments_and_profile_bounds() -> None:
    dep_local = DeploymentSpec(
        "nemotron_local",
        "nemotron-3-nano-30b-a3b",
        "local",
        "nemotron-3-nano-30b-a3b",
        egress_class="local_only",
    )
    dep_or = DeploymentSpec(
        "nemotron_or",
        "nemotron-3-nano-30b-a3b",
        "openrouter",
        "nvidia/nemotron-3-nano-30b-a3b",
        gateway="openrouter",
    )
    cfg = LegionConfig(
        approvals=ApprovalsConfig(
            providers=("local", "openai"),
            models=("nemotron-3-nano-30b-a3b", "gpt-6.2-sol", "gpt-6.1-terra"),
            deployments=("nemotron_local",),
            explicit=True,
        ),
        adapters={
            "codex": AdapterConfig(name="codex", enabled=True, enabled_modes=("implement", "review")),
            "agy": AdapterConfig(name="agy", enabled=True, enabled_modes=("review",)),
            "prime": AdapterConfig(name="prime", enabled=False, enabled_modes=("implement",)),
            "claude": AdapterConfig(name="claude", enabled=False, enabled_modes=("implement", "review")),
        },
    )
    normal = cfg.get_profile("normal")

    # Local deployment approved, OpenRouter deployment of SAME model unapproved.
    c_local = check_adapter_and_model_policy(
        config=cfg,
        profile=normal,
        adapter_name="codex",
        mode="review",
        raw_model="nemotron-3-nano-30b-a3b",
        sensitivity=Sensitivity.LOCAL_ONLY,
        assurance_tier=AssuranceTier.STANDARD,
        kind=TaskKind.CODE_REVIEW,
        requires_shell=False,
        deployment=dep_local,
        author_model=resolve_canonical_model("gpt-6.2-sol"),
    )
    assert c_local.eligible
    c_or = check_adapter_and_model_policy(
        config=cfg,
        profile=normal,
        adapter_name="codex",
        mode="review",
        raw_model="nemotron-3-nano-30b-a3b",
        sensitivity=Sensitivity.NONSENSITIVE,
        assurance_tier=AssuranceTier.STANDARD,
        kind=TaskKind.CODE_REVIEW,
        requires_shell=False,
        deployment=dep_or,
    )
    assert not c_or.eligible
    assert "DEPLOYMENT_UNAPPROVED" in c_or.rejection_reasons
    assert "PROVIDER_UNAPPROVED" in c_or.rejection_reasons

    # Empty allowlist in profile fails closed.
    empty_prof = OperatingProfile(name="empty", restrictions=ProfileRestrictions(allowed_providers=()))
    c_empty = check_adapter_and_model_policy(
        config=cfg,
        profile=empty_prof,
        adapter_name="codex",
        mode="implement",
        raw_model="gpt-6.2-sol",
        sensitivity=Sensitivity.IN_HOUSE,
        assurance_tier=AssuranceTier.STANDARD,
        kind=TaskKind.IMPLEMENTATION,
        requires_shell=True,
    )
    assert not c_empty.eligible
    assert "PROFILE_PROVIDER_RESTRICTED" in c_empty.rejection_reasons

    # Stage 2 failover direction: step-down first for standard, step-up first for high-assurance.
    assert ordered_variants_for_failover(
        "gpt", "sol", variant_floor="terra", variant_ceiling="astra", assurance_tier=AssuranceTier.STANDARD
    ) == ("sol", "terra", "astra")
    assert ordered_variants_for_failover(
        "gpt",
        "sol",
        variant_floor="terra",
        variant_ceiling="astra",
        assurance_tier=AssuranceTier.HIGH_ASSURANCE,
    ) == ("sol", "astra", "terra")

    # Economy profile allows below variant floor for standard (Astra -> Sol/Terra), NOT high-assurance.
    econ = OperatingProfile(
        name="economy",
        preferences=ProfilePreferences(budget_mode="tight"),
        concessions=ProfileConcessions(allow_below_variant_floor=(AssuranceTier.STANDARD,)),
    )
    chosen_std, _ = select_model_in_family(
        config=cfg,
        profile=econ,
        adapter_name="codex",
        family="gpt",
        target_variant="astra",
        variant_floor="astra",
        variant_ceiling="astra",
        assurance_tier=AssuranceTier.STANDARD,
        mode="implement",
        sensitivity=Sensitivity.IN_HOUSE,
        kind=TaskKind.IMPLEMENTATION,
        requires_shell=True,
    )
    assert chosen_std is not None
    assert chosen_std.model == "gpt-6.2-sol"
    assert "allow_below_variant_floor" in chosen_std.concessions_exercised

    chosen_ha, _ = select_model_in_family(
        config=cfg,
        profile=econ,
        adapter_name="codex",
        family="gpt",
        target_variant="astra",
        variant_floor="astra",
        variant_ceiling="astra",
        assurance_tier=AssuranceTier.HIGH_ASSURANCE,
        mode="implement",
        sensitivity=Sensitivity.IN_HOUSE,
        kind=TaskKind.IMPLEMENTATION,
        requires_shell=True,
    )
    assert chosen_ha is None


def test_profile_rejects_boolean_concessions(tmp_path: Path) -> None:
    bad_cfg = tmp_path / "config.toml"
    bad_cfg.write_text(
        "[profiles.bad]\n[profiles.bad.concessions]\ndefer_independent_review = true\n",
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="not a boolean"):
        load_config(bad_cfg)


def test_capabilities_agy_effort_clamping_and_git_guard(tmp_path: Path) -> None:
    eff_carbon, warn_c = resolve_effective_effort("agy", "google/gemini-4-carbon", "review", "xhigh")
    assert eff_carbon == "high"
    assert warn_c is not None
    eff_helium, warn_h = resolve_effective_effort("agy", "google/gemini-4-helium", "implement", "medium")
    assert eff_helium is None
    assert warn_h is not None

    spec = build_worker_command(
        "agy",
        mode="review",
        prompt="check",
        report_path=tmp_path / "r.txt",
        model="gemini-4-carbon",
        effort="xhigh",
    )
    assert "--effort" in spec.argv
    assert spec.argv[spec.argv.index("--effort") + 1] == "high"
    spec_h = build_worker_command(
        "agy",
        mode="implement",
        prompt="edit",
        report_path=tmp_path / "r2.txt",
        model="gemini-4-helium",
        effort="medium",
    )
    assert "--effort" not in spec_h.argv

    prompt = build_worker_prompt("review src/", mode="review", provider="agy")
    assert ".git/*" in prompt


def test_fresh_zero_approval_install_reinstall_preservation_and_doctor(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.toml"
    res = run_install(config_path=cfg_path, non_interactive=True)
    assert res.wrote_config
    assert res.approved_providers == ()
    assert res.approved_models == ()

    # Reinstall preserves existing disabled adapters and approvals.
    set_adapter_enabled(adapter_name="agy", enabled=False, config_path=cfg_path)
    res2 = run_install(config_path=cfg_path, non_interactive=True)
    assert not res2.wrote_config
    cfg_after = load_config(cfg_path)
    assert cfg_after.get_adapter("agy").enabled is False

    doc = run_doctor(config_path=cfg_path)
    assert doc["ok"] is True
    assert doc["approved_provider_count"] == 0


def _mock_interactive_tty(
    monkeypatch: pytest.MonkeyPatch,
    phrase: str,
) -> None:
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(sys.stderr, "isatty", lambda: True)
    monkeypatch.setattr(builtins, "input", lambda _prompt="": phrase)


def test_sensitivity_reclassification_and_scoped_egress_ceremony(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target_file = tmp_path / "doc.txt"
    target_file.write_text("reviewed content\n", encoding="utf-8")

    # Non-TTY caller is refused.
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False)
    with pytest.raises(InvalidInputError, match="interactive TTY"):
        reclassify_sensitivity(
            state_dir=tmp_path,
            campaign_id="c1",
            previous=Sensitivity.IN_HOUSE,
            target=Sensitivity.NONSENSITIVE,
            reason="non-tty attempt",
            scope_paths=[target_file],
        )

    # Autonomous worker cannot self-authorize even with a TTY.
    _mock_interactive_tty(monkeypatch, "RECLASSIFY c1 TO nonsensitive")
    monkeypatch.setenv("LEGION_WORKER_ACTIVE", "1")
    with pytest.raises(InvalidInputError, match="Autonomous workers"):
        reclassify_sensitivity(
            state_dir=tmp_path,
            campaign_id="c1",
            previous=Sensitivity.IN_HOUSE,
            target=Sensitivity.NONSENSITIVE,
            reason="agent claim",
            scope_paths=[target_file],
        )
    monkeypatch.delenv("LEGION_WORKER_ACTIVE")

    # Downgrade without --scope is refused.
    with pytest.raises(InvalidInputError, match="explicit reviewed --scope"):
        reclassify_sensitivity(
            state_dir=tmp_path,
            campaign_id="c1",
            previous=Sensitivity.IN_HOUSE,
            target=Sensitivity.NONSENSITIVE,
            reason="no scope",
            scope_paths=[],
        )

    rec = reclassify_sensitivity(
        state_dir=tmp_path,
        campaign_id="c1",
        previous=Sensitivity.IN_HOUSE,
        target=Sensitivity.NONSENSITIVE,
        reason="public doc",
        scope_paths=[target_file],
    )
    assert rec.new_sensitivity is Sensitivity.NONSENSITIVE

    _mock_interactive_tty(monkeypatch, "AUTHORIZE EGRESS t1 TO prime-direct")
    egress = authorize_exceptional_egress(
        state_dir=tmp_path,
        task_id="t1",
        deployment_id="prime-direct",
        destination_provider="prime-intellect",
        original_sensitivity=Sensitivity.IN_HOUSE,
        scope_paths=[target_file],
        reason="reviewed",
        ttl_sec=600,
    )
    assert (
        verify_egress_authorization(
            state_dir=tmp_path, task_id="t1", deployment_id="prime-direct", scope_paths=[target_file]
        )
        is not None
    )
    # Non-transferable to another deployment.
    assert (
        verify_egress_authorization(
            state_dir=tmp_path, task_id="t1", deployment_id="other-dep", scope_paths=[target_file]
        )
        is None
    )
    # Invalidated immediately when payload changes.
    target_file.write_text("mutated secret\n", encoding="utf-8")
    assert (
        verify_egress_authorization(
            state_dir=tmp_path, task_id="t1", deployment_id="prime-direct", scope_paths=[target_file]
        )
        is None
    )
    # Audit log must not contain raw payload text.
    audit_text = (tmp_path / "telemetry" / "authorizations.jsonl").read_text(encoding="utf-8")
    assert "reviewed content" not in audit_text
    assert egress.auth_id in audit_text


def test_prime_concurrency_cooldown_and_explain_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg = LegionConfig(
        approvals=ApprovalsConfig(providers=("prime-intellect",), models=("intellect-4",)),
        adapters={
            **LegionConfig().adapters,
            "prime": AdapterConfig(
                name="prime",
                enabled=True,
                enabled_modes=("implement",),
                max_concurrent_sessions=1,
                rate_limit_cooldown_sec=90,
            ),
        },
    )
    svc = LegionService(config=cfg, state_dir=tmp_path)
    # First PRIME route succeeds and occupies the single active slot.
    d1 = svc.route(RouteRequest("c1", "t1", "a1", TaskKind.IMPLEMENTATION, Sensitivity.NONSENSITIVE))
    assert d1.selected is not None
    assert d1.selected.provider is Provider.PRIME
    sess = svc.list_sessions()
    assert len(sess["active_dispatches"]) == 1  # type: ignore[arg-type]

    # Side-effect-free explain CLI does not mutate state or acquire leases.
    config = tmp_path / "explain.toml"
    config.write_text("""[approvals]
providers=["local"]
models=["qwen4-35b-a3b"]
""")
    rc = main(
        [
            "route",
            "--config",
            str(config),
            "--campaign-id",
            "c2",
            "--task-id",
            "t2",
            "--attempt-id",
            "a2",
            "--kind",
            "CODE_REVIEW",
            "--sensitivity",
            "local_only",
            "--author-model",
            "intellect-4",
            "--explain",
            "--state-dir",
            str(tmp_path),
            "--json",
        ]
    )
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["profile"] == "normal"
    assert len(svc.list_sessions()["active_dispatches"]) == 1  # type: ignore[arg-type]


def test_failure_classification_and_propose_only_3x_shims(tmp_path: Path) -> None:
    diag_429 = classify_worker_failure(
        provider="prime",
        model="intellect-4",
        mode="implement",
        exit_code=1,
        timed_out=False,
        spawn_error=None,
        stdout_text="",
        stderr_text="HTTP 429 Too Many Requests",
    )
    assert diag_429 is not None
    assert diag_429.failure_class is FailureClass.RATE_LIMIT_429

    diag_flag = classify_worker_failure(
        provider="agy",
        model="gemini-4-helium",
        mode="implement",
        exit_code=2,
        timed_out=False,
        spawn_error=None,
        stdout_text="",
        stderr_text="error: --effort rejected as unsupported",
    )
    assert diag_flag is not None
    assert diag_flag.failure_class is FailureClass.INVALID_FLAG

    now = datetime.now(UTC)
    for idx in range(3):
        append_failure_event(tmp_path, diag_flag.to_record(event_id=f"ev-{idx}", recorded_at_utc=now))

    rows = summarize_failures(tmp_path, min_count=3)
    assert len(rows) == 1
    prop = rows[0]["shim_proposal"]
    assert prop is not None
    assert "supported_efforts = []" in prop["shim_toml"]
    assert "3x INVALID_FLAG" in prop["rationale"]

    shims_dir = tmp_path / "shims.d"
    # Propose-only: shims_dir does not exist until explicitly applied.
    assert not shims_dir.exists()
    applied = apply_proposed_shim(state_dir=tmp_path, shims_dir=shims_dir, signature=diag_flag.signature)
    assert applied.is_file()
    overlays = load_active_shims(shims_dir)
    assert len(overlays) == 1
    assert overlays[0].supported_efforts == ()

    md = export_failure_report_markdown(tmp_path, diag_flag.signature)
    assert diag_flag.signature in md
    assert "Proposed Temporary Shim" in md


def test_review_regressions_live_policy_roundtrip_revocation_and_narrowing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from legion.worker.capabilities import get_capabilities
    from legion.worker.diagnostics import redact_diagnostic_text

    # C1: Fresh zero-approval config rejects LOCAL, PRIME, and metered candidates in LIVE route().
    zero_cfg = LegionConfig(
        approvals=ApprovalsConfig(providers=(), models=(), deployments=(), explicit=True),
        adapters={
            "codex": AdapterConfig(name="codex", enabled=False),
            "agy": AdapterConfig(name="agy", enabled=False),
            "prime": AdapterConfig(name="prime", enabled=False),
            "claude": AdapterConfig(name="claude", enabled=False),
        },
    )
    svc = LegionService(config=zero_cfg, state_dir=tmp_path / "zero_state")
    d_local = svc.route(RouteRequest("c1-local", "t1", "a1", TaskKind.IMPLEMENTATION, Sensitivity.LOCAL_ONLY))
    assert d_local.decision == "NO_ELIGIBLE_PROVIDER"
    d_cloud = svc.route(
        RouteRequest("c1-cloud", "t2", "a1", TaskKind.IMPLEMENTATION, Sensitivity.NONSENSITIVE)
    )
    assert d_cloud.decision == "NO_ELIGIBLE_PROVIDER"

    # H1: raw_model=None fails closed.
    c_none = check_adapter_and_model_policy(
        config=LegionConfig(),
        profile=LegionConfig().get_profile("normal"),
        adapter_name="codex",
        mode="review",
        raw_model=None,
        sensitivity=Sensitivity.NONSENSITIVE,
        assurance_tier=AssuranceTier.HIGH_ASSURANCE,
        kind=TaskKind.CODE_REVIEW,
        requires_shell=False,
    )
    assert not c_none.eligible
    assert "MODEL_UNRESOLVED" in c_none.rejection_reasons

    # H2: standard CODE_REVIEW rejects identical model and provider-only unknown identity.
    sol = resolve_canonical_model("gpt-6.2-sol")
    assert sol is not None
    v_same = evaluate_review_independence(
        sol,
        sol,
        kind=TaskKind.CODE_REVIEW,
        assurance_tier=AssuranceTier.STANDARD,
        author_provider="openai",
        reviewer_provider="openrouter",
    )
    assert not v_same.effective_required_met
    assert v_same.disposition is ReviewDisposition.UNSATISFIED

    v_unknown = evaluate_review_independence(
        None,
        sol,
        kind=TaskKind.CODE_REVIEW,
        assurance_tier=AssuranceTier.STANDARD,
        author_provider="openrouter",
        reviewer_provider="openai",
    )
    assert not v_unknown.effective_required_met
    assert v_unknown.disposition is ReviewDisposition.UNSATISFIED

    # H3: Non-destructive set_adapter_enabled preserves [mandatory], [profiles.custom], [deployments], version_pins.
    rich_cfg = tmp_path / "rich.toml"
    rich_cfg.write_text(
        '[routing]\ndefault_profile = "custom"\n\n'
        '[mandatory]\nprohibitions = ["gpt-6-luna"]\n\n'
        '[approvals]\nproviders = ["openai"]\nmodels = ["gpt-6.2-sol"]\ndeployments = ["nemotron_local"]\n\n'
        '[adapters.codex]\nenabled = true\nenabled_modes = ["implement", "review"]\n'
        '[adapters.codex.version_pins]\n"gpt.sol" = "6.2"\n\n'
        '[deployments.nemotron_local]\nmodel = "nemotron-3-nano-30b-a3b"\nprovider = "local"\n\n'
        '[profiles.custom]\ndescription = "keep me"\n[profiles.custom.preferences]\nbudget_mode = "tight"\n',
        encoding="utf-8",
    )
    set_adapter_enabled(adapter_name="agy", enabled=False, config_path=rich_cfg)
    reloaded = load_config(rich_cfg)
    assert reloaded.default_profile == "custom"
    assert reloaded.mandatory_prohibitions == ("gpt-6-luna",)
    assert "nemotron_local" in reloaded.deployments
    assert reloaded.get_adapter("codex").version_pins == {"gpt.sol": "6.2"}

    # H4: Grant followed by revocation fails verification; directory manifest drift invalidates hash.
    scope_dir = tmp_path / "scope_dir"
    scope_dir.mkdir()
    (scope_dir / "x.txt").write_text("v1\n", encoding="utf-8")
    _mock_interactive_tty(monkeypatch, "AUTHORIZE EGRESS t_rev TO dep1")
    eg = authorize_exceptional_egress(
        state_dir=tmp_path,
        task_id="t_rev",
        deployment_id="dep1",
        destination_provider="prime-intellect",
        original_sensitivity=Sensitivity.IN_HOUSE,
        scope_paths=[scope_dir],
        reason="ok",
        ttl_sec=600,
    )
    assert (
        verify_egress_authorization(
            state_dir=tmp_path,
            task_id="t_rev",
            deployment_id="dep1",
            scope_paths=[scope_dir],
            destination_provider="prime-intellect",
            original_sensitivity=Sensitivity.IN_HOUSE,
        )
        is not None
    )
    # Provider mismatch fails.
    assert (
        verify_egress_authorization(
            state_dir=tmp_path,
            task_id="t_rev",
            deployment_id="dep1",
            scope_paths=[scope_dir],
            destination_provider="openai",
        )
        is None
    )
    # Revoking via API invalidates verification immediately.
    revoke_egress_authorization(state_dir=tmp_path, auth_id=eg.auth_id, reason="no longer needed")
    assert (
        verify_egress_authorization(
            state_dir=tmp_path, task_id="t_rev", deployment_id="dep1", scope_paths=[scope_dir]
        )
        is None
    )

    # H6: Atomic PRIME replay succeeds even when capacity is saturated.
    p_cfg = LegionConfig(
        approvals=ApprovalsConfig(providers=("prime-intellect",), models=("intellect-4",)),
        adapters={
            **LegionConfig().adapters,
            "prime": AdapterConfig(
                name="prime", enabled=True, enabled_modes=("implement",), max_concurrent_sessions=1
            ),
        },
    )
    p_svc = LegionService(config=p_cfg, state_dir=tmp_path / "prime_state")
    r1 = p_svc.route(RouteRequest("c1", "t1", "a1", TaskKind.IMPLEMENTATION, Sensitivity.NONSENSITIVE))
    r1_replay = p_svc.route(RouteRequest("c1", "t1", "a1", TaskKind.IMPLEMENTATION, Sensitivity.NONSENSITIVE))
    assert r1.dispatch_id == r1_replay.dispatch_id
    assert r1_replay.lease_replayed is True

    # H7: Shim path traversal rejected, worker rejected, and narrowing-only cannot expand capabilities.
    with pytest.raises(InvalidInputError, match="Invalid shim signature"):
        apply_proposed_shim(state_dir=tmp_path, shims_dir=tmp_path / "s", signature="../evil")
    monkeypatch.setenv("LEGION_WORKER_ACTIVE", "1")
    with pytest.raises(InvalidInputError, match="Autonomous workers"):
        apply_proposed_shim(state_dir=tmp_path, shims_dir=tmp_path / "s", signature="0123456789abcdef")
    monkeypatch.delenv("LEGION_WORKER_ACTIVE")

    esc_dir = tmp_path / "esc_shims"
    esc_dir.mkdir()
    (esc_dir / "0123456789abcdef.toml").write_text(
        'schema_version = 1\nsignature = "0123456789abcdef"\nprovider = "agy"\nmodel = "gemini-4-carbon"\n'
        'supports_implement_shell = true\nsupported_efforts = ["low", "medium", "high", "xhigh"]\n',
        encoding="utf-8",
    )
    caps = get_capabilities("agy", "gemini-4-carbon", "implement", shims=load_active_shims(esc_dir))
    assert caps.supports_implement_shell is False
    assert "xhigh" not in caps.supported_efforts

    # M3: Bearer and token assignment redaction.
    redacted = redact_diagnostic_text("Authorization: Bearer secret_token_12345 api_key=my_secret_999")
    assert "secret_token_12345" not in redacted
    assert "my_secret_999" not in redacted


def test_install_edit_preserves_comments_and_dates(tmp_path: Path) -> None:
    cfg = tmp_path / "config.toml"
    original = "# retain this\ncreated = 2026-12-01T13:00:00Z # UTC\n"
    cfg.write_text(original + "[adapters.codex]\nenabled = true # switch\n")
    set_adapter_enabled(adapter_name="codex", enabled=False, config_path=cfg)
    assert original in cfg.read_text()
    assert "enabled = false # switch" in cfg.read_text()


def test_mismatched_shim_is_ignored(tmp_path: Path) -> None:
    (tmp_path / "0123456789abcdef.toml").write_text(
        'schema_version=1\nsignature="fedcba9876543210"\nprovider="agy"\nsupported_efforts=[]\n'
    )
    assert load_active_shims(tmp_path) == ()


def test_rate_limit_text_in_worker_output_is_not_a_cooldown() -> None:
    diag = classify_worker_failure(
        provider="codex",
        model="gpt-6.2-sol",
        mode="review",
        exit_code=1,
        timed_out=False,
        spawn_error=None,
        stdout_text="HTTP 429 Too Many Requests",
        stderr_text="test failed at line 429",
    )
    assert diag is not None
    assert diag.failure_class is not FailureClass.RATE_LIMIT_429


def test_campaign_sensitivity_binding_downgrade_rejection_and_reclassify_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text(
        '[approvals]\nproviders = ["prime-intellect"]\nmodels = ["intellect-4"]\n\n'
        '[adapters.prime]\nenabled = true\nenabled_modes = ["implement"]\n',
        encoding="utf-8",
    )
    state_dir = tmp_path / "state"
    cfg = load_config(cfg_path)
    svc = LegionService(config=cfg, state_dir=state_dir)

    # First route binds campaign c_sens to in_house (even if no provider is eligible).
    dec = svc.route(RouteRequest("c_sens", "t1", "a1", TaskKind.IMPLEMENTATION, Sensitivity.IN_HOUSE))
    assert dec.selected is None
    assert svc.get_campaign_sensitivity("c_sens") is Sensitivity.IN_HOUSE

    # Unauthorized downgrade to nonsensitive is rejected.
    with pytest.raises(ExecPolicyError) as exc_info:
        svc.route(RouteRequest("c_sens", "t2", "a1", TaskKind.IMPLEMENTATION, Sensitivity.NONSENSITIVE))
    assert exc_info.value.error_code == "SENSITIVITY_DOWNGRADE_UNAUTHORIZED"

    # CLI `sensitivity show` reports stored tier.
    rc = main(
        [
            "--config",
            str(cfg_path),
            "--state-dir",
            str(state_dir),
            "--json",
            "sensitivity",
            "show",
            "--campaign-id",
            "c_sens",
        ]
    )
    assert rc == 0
    assert json.loads(capsys.readouterr().out)["sensitivity"] == "in_house"

    # CLI `sensitivity reclassify` with interactive TTY + --scope downgrades cleanly.
    reviewed = tmp_path / "reviewed.md"
    reviewed.write_text("public spec\n", encoding="utf-8")
    _mock_interactive_tty(monkeypatch, "RECLASSIFY c_sens TO nonsensitive")
    rc = main(
        [
            "--config",
            str(cfg_path),
            "--state-dir",
            str(state_dir),
            "--json",
            "sensitivity",
            "reclassify",
            "--campaign-id",
            "c_sens",
            "--to",
            "nonsensitive",
            "--reason",
            "scrubbed for open release",
            "--scope",
            str(reviewed),
        ]
    )
    assert rc == 0
    assert json.loads(capsys.readouterr().out)["new_sensitivity"] == "nonsensitive"

    # Routing as nonsensitive now succeeds on PRIME.
    dec2 = svc.route(RouteRequest("c_sens", "t2", "a1", TaskKind.IMPLEMENTATION, Sensitivity.NONSENSITIVE))
    assert dec2.selected is not None
    assert dec2.selected.provider is Provider.PRIME


def test_exceptional_egress_routing_revalidation_and_revocation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text(
        '[approvals]\nproviders = ["prime-intellect"]\nmodels = ["intellect-4"]\n\n'
        '[adapters.prime]\nenabled = true\nenabled_modes = ["implement"]\n',
        encoding="utf-8",
    )
    state_dir = tmp_path / "state"
    cfg = load_config(cfg_path)
    svc = LegionService(config=cfg, state_dir=state_dir)

    scope_file = tmp_path / "slice.py"
    scope_file.write_text("print('ok')\n", encoding="utf-8")

    # Without egress authorization, in_house cannot route to PRIME.
    blocked = svc.route(
        RouteRequest(
            "c_eg",
            "t_eg",
            "a0",
            TaskKind.IMPLEMENTATION,
            Sensitivity.IN_HOUSE,
            egress_scope=(str(scope_file),),
        )
    )
    assert blocked.selected is None

    # Authorize scoped egress via CLI.
    _mock_interactive_tty(monkeypatch, "AUTHORIZE EGRESS t_eg TO prime")
    rc = main(
        [
            "--config",
            str(cfg_path),
            "--state-dir",
            str(state_dir),
            "--json",
            "egress",
            "authorize",
            "--task-id",
            "t_eg",
            "--deployment",
            "prime",
            "--provider",
            "prime-intellect",
            "--sensitivity",
            "in_house",
            "--scope",
            str(scope_file),
            "--reason",
            "reviewed slice",
            "--ttl-sec",
            "600",
        ]
    )
    assert rc == 0
    eg_payload = json.loads(capsys.readouterr().out)
    auth_id = eg_payload["auth_id"]

    # Routing with matching --egress-scope selects PRIME and persists egress_auth_id.
    routed = svc.route(
        RouteRequest(
            "c_eg",
            "t_eg",
            "a1",
            TaskKind.IMPLEMENTATION,
            Sensitivity.IN_HOUSE,
            egress_scope=(str(scope_file),),
        )
    )
    assert routed.selected is not None
    assert routed.selected.provider is Provider.PRIME
    assert routed.dispatch_id is not None
    disp = svc.get_dispatch(dispatch_id=routed.dispatch_id)
    assert disp.egress_auth_id == auth_id
    assert disp.egress_scope == (str(scope_file),)

    # Live revalidation succeeds while valid, then fails if scoped file mutates or auth is revoked.
    svc._revalidate(disp, "prime")
    scope_file.write_text("print('mutated secret')\n", encoding="utf-8")
    with pytest.raises(ExecPolicyError, match="no longer valid"):
        svc._revalidate(disp, "prime")

    # Restore file content, then revoke via CLI: revalidation must still fail.
    scope_file.write_text("print('ok')\n", encoding="utf-8")
    svc._revalidate(disp, "prime")
    rc = main(
        [
            "--config",
            str(cfg_path),
            "--state-dir",
            str(state_dir),
            "--json",
            "egress",
            "revoke",
            "--auth-id",
            auth_id,
            "--reason",
            "completed",
        ]
    )
    assert rc == 0
    assert json.loads(capsys.readouterr().out)["event"] == "egress_revocation"
    with pytest.raises(ExecPolicyError, match="no longer valid"):
        svc._revalidate(disp, "prime")


def test_prime_heartbeat_keeps_running_dispatch_alive_and_silent_expires(tmp_path: Path) -> None:
    class _ManualClock:
        def __init__(self, current: datetime) -> None:
            self.current = current

        def now_utc(self) -> datetime:
            return self.current

    clock = _ManualClock(datetime(2026, 12, 29, 12, 0, tzinfo=UTC))
    cfg = LegionConfig(
        approvals=ApprovalsConfig(providers=("prime-intellect",), models=("intellect-4",)),
        adapters={
            **LegionConfig().adapters,
            "prime": AdapterConfig(
                name="prime", enabled=True, enabled_modes=("implement",), max_concurrent_sessions=1
            ),
        },
    )
    svc = LegionService(config=cfg, state_dir=tmp_path, clock=clock)

    r1 = svc.route(RouteRequest("c_hb", "t1", "a1", TaskKind.IMPLEMENTATION, Sensitivity.NONSENSITIVE))
    assert r1.dispatch_id is not None
    svc._store.claim_dispatch_for_exec(
        dispatch_id=r1.dispatch_id,
        lease_id=None,
        cmd_basename="prime-agent",
        allowed_binaries=("prime-agent",),
        now_utc=clock.now_utc(),
    )

    # Advance 10 minutes and heartbeat: slot must remain occupied after 20 minutes total (> 900s).
    clock.current += timedelta(minutes=10)
    svc._store.heartbeat_dispatch(r1.dispatch_id, now_utc=clock.now_utc())
    clock.current += timedelta(minutes=10)
    r2_blocked = svc.route(
        RouteRequest("c_hb", "t2", "a1", TaskKind.IMPLEMENTATION, Sensitivity.NONSENSITIVE)
    )
    assert r2_blocked.selected is None
    assert svc.get_dispatch(dispatch_id=r1.dispatch_id).state is DispatchState.RUNNING

    # Advance 16 minutes without heartbeat: silent RUNNING worker expires and frees capacity.
    clock.current += timedelta(minutes=16)
    r2_ok = svc.route(RouteRequest("c_hb", "t2", "a2", TaskKind.IMPLEMENTATION, Sensitivity.NONSENSITIVE))
    assert r2_ok.selected is not None
    assert r2_ok.selected.provider is Provider.PRIME
    assert svc.get_dispatch(dispatch_id=r1.dispatch_id).state is DispatchState.TIMED_OUT

    # Replaying the timed-out attempt must be rejected.
    with pytest.raises(InvalidInputError, match="Terminal dispatch replay"):
        svc.route(RouteRequest("c_hb", "t1", "a1", TaskKind.IMPLEMENTATION, Sensitivity.NONSENSITIVE))
