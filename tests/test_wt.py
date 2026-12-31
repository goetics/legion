"""Tests for cross-platform parallel Git worktree isolation (`legion wt`)."""

from __future__ import annotations

import hashlib
import json
import shutil
import sqlite3
import subprocess
import sys
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from legion.cli.main import main
from legion.config import LegionConfig, load_config
from legion.domain.errors import (
    EXIT_INVALID_INPUT,
    EXIT_OK,
    EXIT_POLICY_VIOLATION,
    ConfigError,
    InvalidInputError,
)
from legion.domain.models import (
    AssuranceTier,
    ModelResolution,
    Provider,
    ProviderQuotaSnapshot,
    QuotaProvider,
    QuotaStatus,
    RouteRequest,
    Sensitivity,
    TaskKind,
)
from legion.install import run_install
from legion.state.store import CoordStore
from legion.wt import (
    compute_wt_port,
    create_wt,
    diff_wt,
    list_wt,
    probe_cow,
    teardown_wt,
)
from legion.wt.engine import _find_cwd_pids


def _git(cwd: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(cwd), *args],
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def _init_repo(root: Path) -> Path:
    repo = root / "sample-repo"
    repo.mkdir(parents=True, exist_ok=True)
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "user.name", "Test User")
    (repo / "README.md").write_text("hello\n", encoding="utf-8")
    (repo / "app.py").write_text("def greet() -> str:\n    return 'hi'\n", encoding="utf-8")
    _git(repo, "add", "README.md", "app.py")
    _git(repo, "commit", "-m", "init")
    return repo


class _StaticClock:
    def __init__(self, now: datetime) -> None:
        self._now = now

    def now_utc(self) -> datetime:
        return self._now

    def monotonic(self) -> float:
        return 100.0


def test_same_mount_path_cow_copy_allowlist_and_wal_guard(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    repo = _init_repo(tmp_path)
    state_dir = tmp_path / "legion-state"

    # Seed .env, .wtallow, and a WAL-mode SQLite DB with uncheckpointed rows in -wal.
    (repo / ".env").write_text("SECRET_FLAG=alpha\n", encoding="utf-8")
    (repo / ".wtallow").write_text(
        "# extra allowlisted files\nstate.sqlite\nanalytics.duckdb\n", encoding="utf-8"
    )

    # Create WAL-mode SQLite DB and keep an active reader so -wal stays non-empty.
    db_path = repo / "state.sqlite"
    writer = sqlite3.connect(db_path)
    writer.execute("PRAGMA journal_mode=WAL")
    writer.execute("PRAGMA wal_autocheckpoint=0")
    writer.execute("CREATE TABLE items (id INTEGER PRIMARY KEY, val TEXT)")
    writer.execute("INSERT INTO items VALUES (1, 'from-wal')")
    writer.commit()

    # Keep -wal non-empty for duckdb guard test too.
    duck_path = repo / "analytics.duckdb"
    duck_path.write_bytes(b"duckdb-header")
    Path(f"{duck_path}-wal").write_bytes(b"uncheckpointed-wal-bytes")

    # Hard-reject .venv / .git / __pycache__ via --allow
    with pytest.raises(InvalidInputError):
        create_wt(stamp="bad-venv", allow_csv=".env,.venv", no_sync=True, cwd=repo, state_dir=state_dir)
    with pytest.raises(InvalidInputError):
        create_wt(stamp="bad-git", allow_csv=".git/config", no_sync=True, cwd=repo, state_dir=state_dir)
    with pytest.raises(InvalidInputError):
        create_wt(stamp="bad-pyc", allow_csv="pkg/__pycache__", no_sync=True, cwd=repo, state_dir=state_dir)

    try:
        wal_file = Path(f"{db_path}-wal")
        assert wal_file.is_file()
        assert wal_file.stat().st_size > 0

        monkeypatch.chdir(repo)
        rc = main(["--state-dir", str(state_dir), "wt", "create", "--stamp", "s1", "--no-sync"])
        assert rc == EXIT_OK
        captured = capsys.readouterr()
        wt_dir = Path(captured.out.strip())

        # Same-mount ../.wt/<repo>-<stamp> pathing (never /tmp)
        assert wt_dir == (repo.parent / ".wt" / f"{repo.name}-s1").resolve()
        assert wt_dir.stat().st_dev == repo.stat().st_dev

        # .env copied cleanly
        assert (wt_dir / ".env").read_text(encoding="utf-8") == "SECRET_FLAG=alpha\n"

        # SQLite WAL DB was safely backed up (contains WAL row without dirty -wal)
        copied_db = wt_dir / "state.sqlite"
        assert copied_db.is_file()
        assert not Path(f"{copied_db}-wal").exists()
        check_conn = sqlite3.connect(copied_db)
        try:
            rows = check_conn.execute("SELECT val FROM items").fetchall()
            assert rows == [("from-wal",)]
        finally:
            check_conn.close()

        # DuckDB with non-empty -wal was skipped with warning on stderr
        assert not (wt_dir / "analytics.duckdb").exists()
        assert "analytics.duckdb" in captured.err

        # .wt-env populated with deterministic WT_PORT in 20000..59999 and excluded from git status
        wt_env = (wt_dir / ".wt-env").read_text(encoding="utf-8")
        expected_port = compute_wt_port("s1")
        assert 20_000 <= expected_port <= 59_999
        assert f"WT_STAMP=s1\nWT_PORT={expected_port}\n" in wt_env
        assert ".wt-env" not in _git(wt_dir, "status", "--porcelain")
    finally:
        writer.close()

    # Probe returns valid fs_dev and bool cow_supported
    probe = probe_cow(repo)
    assert probe.fs_dev == repo.stat().st_dev
    assert isinstance(probe.cow_supported, bool)


def test_wt_diff_applies_cleanly_without_mutating_worktree_index(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path)
    state_dir = tmp_path / "legion-state"
    res = create_wt(stamp="diff-test", no_sync=True, cwd=repo, state_dir=state_dir)
    wt_dir = Path(res.wt_dir)

    # Modify tracked file and add a new untracked file
    (wt_dir / "app.py").write_text("def greet() -> str:\n    return 'hello world'\n", encoding="utf-8")
    (wt_dir / "new_mod.py").write_text("VALUE = 42\n", encoding="utf-8")

    index_rel = _git(wt_dir, "rev-parse", "--git-path", "index")
    live_index = (wt_dir / index_rel).resolve() if not Path(index_rel).is_absolute() else Path(index_rel)
    index_hash_before = hashlib.sha256(live_index.read_bytes()).hexdigest()
    status_before = _git(wt_dir, "status", "--porcelain", "-uall")

    patch_bytes = diff_wt("diff-test", cwd=repo)
    stat_bytes = diff_wt("diff-test", stat_only=True, cwd=repo)

    # Live index and status were NOT mutated
    assert hashlib.sha256(live_index.read_bytes()).hexdigest() == index_hash_before
    assert _git(wt_dir, "status", "--porcelain", "-uall") == status_before

    # Patch excludes .wt-env and includes both tracked + untracked files
    patch_text = patch_bytes.decode("utf-8")
    assert ".wt-env" not in patch_text
    assert "app.py" in patch_text
    assert "new_mod.py" in patch_text
    assert "new_mod.py" in stat_bytes.decode("utf-8")

    # Apply patch cleanly onto primary repo
    apply_proc = subprocess.run(
        ["git", "-C", str(repo), "apply", "--3way"],
        input=patch_bytes,
        capture_output=True,
        check=False,
    )
    assert apply_proc.returncode == 0, apply_proc.stderr.decode("utf-8")
    assert (repo / "new_mod.py").read_text(encoding="utf-8") == "VALUE = 42\n"
    assert "hello world" in (repo / "app.py").read_text(encoding="utf-8")
    assert not (repo / ".wt-env").exists()


def test_wt_teardown_dirty_backup_ref_and_lock_guard(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    repo = _init_repo(tmp_path)
    state_dir = tmp_path / "legion-state"
    res = create_wt(stamp="bkp1", no_sync=True, cwd=repo, state_dir=state_dir)
    wt_dir = Path(res.wt_dir)

    secret_bytes = b"binary\x00payload\nline2\n"
    (wt_dir / "untracked.bin").write_bytes(secret_bytes)
    (wt_dir / "README.md").write_text("dirty edit\n", encoding="utf-8")

    # Lock worktree and confirm teardown refuses without --force-locked
    _git(repo, "worktree", "lock", str(wt_dir))
    monkeypatch.chdir(repo)
    rc_locked = main(["--state-dir", str(state_dir), "wt", "teardown", "bkp1"])
    assert rc_locked == EXIT_POLICY_VIOLATION
    assert wt_dir.exists()

    # Force-locked teardown creates refs/wt-backup/bkp1 and removes worktree
    rc_ok = main(["--state-dir", str(state_dir), "--json", "wt", "teardown", "bkp1", "--force-locked"])
    assert rc_ok == EXIT_OK
    out = capsys.readouterr()
    payload = json.loads(out.out)
    assert payload["backup_ref"] == "refs/wt-backup/bkp1"
    assert not wt_dir.exists()
    assert "refs/wt-backup/bkp1" in out.err

    # Byte-exact recovery post-deletion via git show
    recovered_bin = subprocess.run(
        ["git", "-C", str(repo), "show", "refs/wt-backup/bkp1:untracked.bin"],
        capture_output=True,
        check=True,
    ).stdout
    assert recovered_bin == secret_bytes
    recovered_md = _git(repo, "show", "refs/wt-backup/bkp1:README.md")
    assert recovered_md == "dirty edit"

    # .wt-env must NOT be committed in the backup snapshot
    show_env = subprocess.run(
        ["git", "-C", str(repo), "show", "refs/wt-backup/bkp1:.wt-env"],
        capture_output=True,
        check=False,
    )
    assert show_env.returncode != 0


def test_wt_teardown_prune_merged_detects_squash_merge(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path)
    state_dir = tmp_path / "legion-state"

    # Branch 1: squash-merged into main
    res1 = create_wt(stamp="sq1", no_sync=True, cwd=repo, state_dir=state_dir)
    wt1 = Path(res1.wt_dir)
    (wt1 / "feature.py").write_text("X = 1\n", encoding="utf-8")
    _git(wt1, "add", "feature.py")
    _git(wt1, "commit", "-m", "feat: part 1")
    (wt1 / "feature.py").write_text("X = 2\n", encoding="utf-8")
    _git(wt1, "add", "feature.py")
    _git(wt1, "commit", "-m", "feat: part 2")

    # Squash-merge onto main (distinct commit SHA, not an ancestor)
    _git(repo, "merge", "--squash", "agent/sq1")
    _git(repo, "commit", "-m", "feat: squashed")

    # Confirm agent/sq1 is NOT a git ancestor of main
    anc = subprocess.run(
        ["git", "-C", str(repo), "merge-base", "--is-ancestor", "agent/sq1", "main"],
        check=False,
    )
    assert anc.returncode != 0

    td1 = teardown_wt("sq1", prune_merged=True, cwd=repo, state_dir=state_dir)
    assert td1.branch_deleted is True
    branches_after = _git(repo, "branch", "--list", "agent/sq1")
    assert branches_after == ""

    # Branch 2: unmerged work must NOT be deleted by --prune-merged
    res2 = create_wt(stamp="unm1", no_sync=True, cwd=repo, state_dir=state_dir)
    wt2 = Path(res2.wt_dir)
    (wt2 / "other.py").write_text("Y = 99\n", encoding="utf-8")
    _git(wt2, "add", "other.py")
    _git(wt2, "commit", "-m", "wip: unmerged")

    td2 = teardown_wt("unm1", prune_merged=True, cwd=repo, state_dir=state_dir)
    assert td2.branch_deleted is False
    assert "agent/unm1" in _git(repo, "branch", "--list", "agent/unm1")


def test_wt_teardown_reaps_detached_cwd_orphan_process(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path)
    state_dir = tmp_path / "legion-state"
    res = create_wt(stamp="orphan1", no_sync=True, cwd=repo, state_dir=state_dir)
    wt_dir = Path(res.wt_dir)

    orphan = subprocess.Popen(
        ["sleep", "120"],
        cwd=wt_dir,
        start_new_session=True,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        # Give the kernel a moment to settle cwd
        time.sleep(0.05)
        assert orphan.poll() is None

        td = teardown_wt("orphan1", no_backup=True, delete_branch=True, cwd=repo, state_dir=state_dir)
        assert orphan.pid in td.reaped_pids
        exit_code = orphan.wait(timeout=2.0)
        assert exit_code != 0
    finally:
        if orphan.poll() is None:
            orphan.kill()
            orphan.wait(timeout=2.0)


def test_wt_lease_linkage_jsonl_and_legion_report(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    repo = _init_repo(tmp_path)
    state_dir = tmp_path / "legion-state"

    # Create a real active lease in CoordStore
    now = datetime.now(UTC)
    clock = _StaticClock(now)
    store = CoordStore(state_dir / "state" / "coord.sqlite3")
    store.record_poll_success(
        ProviderQuotaSnapshot(
            provider=QuotaProvider.GOOGLE,
            status=QuotaStatus.FRESH,
            poll_started_at_utc=now - timedelta(seconds=2),
            polled_at_utc=now - timedelta(seconds=1),
            used_5h_bps=1000,
            reset_5h_at_utc=now + timedelta(hours=4),
            used_wk_bps=2000,
            reset_wk_at_utc=now + timedelta(days=4),
        ),
        accounting_lag_sec=30,
    )
    _, lease, _, _, _ = store.admit_route_atomically(
        request=RouteRequest(
            campaign_id="camp-wt",
            task_id="t-1",
            attempt_id="a-1",
            kind=TaskKind.IMPLEMENTATION,
            sensitivity=Sensitivity.IN_HOUSE,
            assurance_tier=AssuranceTier.STANDARD,
        ),
        est_tokens=50_000,
        req_5h_bps=200,
        req_wk_bps=100,
        clock=clock,
        resolutions={
            QuotaProvider.GOOGLE: ModelResolution(
                role="legion_inhouse_worker",
                provider=Provider.GOOGLE,
                model="google/gemini-4-helium",
                harness_alias="Gemini Helium (Medium)",
                effort="medium",
                catalog_revision="test",
            ),
            QuotaProvider.OPENAI: ModelResolution(
                role="legion_inhouse_worker",
                provider=Provider.OPENAI,
                model="openai/gpt-6.2-sol",
                harness_alias="gpt-6.2-sol",
                effort="medium",
                catalog_revision="test",
            ),
        },
        excluded={QuotaProvider.OPENAI: ("TEST_EXCLUDED",)},
        config=LegionConfig(),
    )
    assert lease is not None

    # Bind worktree to lease on create
    created = create_wt(
        stamp="leased1",
        lease_id=lease.lease_id,
        no_sync=True,
        cwd=repo,
        state_dir=state_dir,
    )
    assert created.lease_id == lease.lease_id

    # wt list shows bound lease
    listed = list_wt(cwd=repo, state_dir=state_dir)
    wt_entries = [e for e in listed.worktrees if e.path == created.wt_dir]
    assert len(wt_entries) == 1
    assert wt_entries[0].lease_id == lease.lease_id
    assert wt_entries[0].lease_state == "active"
    assert wt_entries[0].worktree_state == "bound"

    # Teardown marks lease worktree torn_down and emits wt.teardown
    td = teardown_wt("leased1", delete_branch=True, cwd=repo, state_dir=state_dir)
    assert td.lease_id == lease.lease_id

    leases = store.list_worktree_leases()
    assert len(leases) == 1
    assert leases[0].worktree_state == "torn_down"

    # Verify JSONL telemetry events
    wt_log = state_dir / "telemetry" / "worktrees.jsonl"
    assert wt_log.is_file()
    events = [json.loads(line) for line in wt_log.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert [e["event"] for e in events] == ["wt.create", "wt.teardown"]
    assert events[0]["lease_id"] == lease.lease_id
    assert events[1]["branch_deleted"] is True

    # Verify legion report summarizes wt.* telemetry via DuckDB
    monkeypatch.chdir(repo)
    rc = main(["--state-dir", str(state_dir), "--json", "report"])
    assert rc == EXIT_OK
    report = json.loads(capsys.readouterr().out)
    assert report["worktrees"]["creates"] == 1
    assert report["worktrees"]["teardowns"] == 1
    assert report["worktrees"]["branches_deleted"] == 1

    # Invalid probe target returns EXIT_INVALID_INPUT
    rc_bad = main(["wt", "probe", str(tmp_path / "does-not-exist")])
    assert rc_bad == EXIT_INVALID_INPUT


def test_find_cwd_pids_darwin_lsof_parses_stdout_on_returncode_1(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _fake_which(name: str) -> str | None:
        return "/usr/sbin/lsof" if name == "lsof" else None

    def _fake_run(
        cmd: list[str],
        *,
        capture_output: bool = False,
        check: bool = False,
    ) -> subprocess.CompletedProcess[bytes]:
        return subprocess.CompletedProcess(
            args=cmd,
            returncode=1,
            stdout=b"p4242\nf/path\n",
            stderr=b"lsof: warning\n",
        )

    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(shutil, "which", _fake_which)
    monkeypatch.setattr(subprocess, "run", _fake_run)

    assert _find_cwd_pids(tmp_path) == [4242]


def test_wt_base_dir_config_and_cli_lifecycle(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    repo = _init_repo(tmp_path)
    state_dir = tmp_path / "legion-state"
    custom_wt_base = tmp_path / "custom-worktrees"
    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text(f'[wt]\nbase_dir = "{custom_wt_base}"\n', encoding="utf-8")

    cfg = load_config(cfg_path)
    assert cfg.wt_base_dir == custom_wt_base

    # Validation errors on invalid [wt] config
    bad_rel = tmp_path / "bad-rel.toml"
    bad_rel.write_text('[wt]\nbase_dir = "relative/wt"\n', encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config(bad_rel)

    bad_empty = tmp_path / "bad-empty.toml"
    bad_empty.write_text('[wt]\nbase_dir = "   "\n', encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config(bad_empty)

    bad_tbl = tmp_path / "bad-tbl.toml"
    bad_tbl.write_text('wt = "not-a-table"\n', encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config(bad_tbl)

    # Rejects worktree base inside the repository
    with pytest.raises(InvalidInputError):
        create_wt(stamp="inside", no_sync=True, cwd=repo, state_dir=state_dir, wt_base_dir=repo / "nested")

    # End-to-end CLI: create, diff, teardown using config.toml [wt].base_dir
    monkeypatch.chdir(repo)
    rc = main(
        [
            "--config",
            str(cfg_path),
            "--state-dir",
            str(state_dir),
            "wt",
            "create",
            "--stamp",
            "cfg1",
            "--no-sync",
        ]
    )
    assert rc == EXIT_OK
    expected_wt = (custom_wt_base / f"{repo.name}-cfg1").resolve()
    assert Path(capsys.readouterr().out.strip()) == expected_wt
    assert expected_wt.is_dir()
    assert not (repo.parent / ".wt").exists()

    (expected_wt / "README.md").write_text("changed\n", encoding="utf-8")
    rc = main(["--config", str(cfg_path), "wt", "diff", "cfg1", "--stat"])
    assert rc == EXIT_OK
    assert "README.md" in capsys.readouterr().out

    rc = main(
        [
            "--config",
            str(cfg_path),
            "--state-dir",
            str(state_dir),
            "wt",
            "teardown",
            "cfg1",
            "--delete-branch",
        ]
    )
    assert rc == EXIT_OK
    assert not expected_wt.exists()


def test_fresh_install_includes_commented_wt_base_dir(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.toml"
    res = run_install(config_path=cfg_path, non_interactive=True)
    assert res.wrote_config is True
    raw = cfg_path.read_text(encoding="utf-8")
    assert "# [wt]" in raw
    assert '# base_dir = "~/worktrees"' in raw
    assert "parallel to the repo dir" in raw
    assert load_config(cfg_path).wt_base_dir is None
