"""Tests for [paths] scratch_dir config, overrides, CLI, install/doctor, and env injection."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

from legion.cli.main import main
from legion.config import (
    LegionConfig,
    PathsConfig,
    build_scratch_env,
    load_config,
    resolve_scratch_dir,
)
from legion.domain.errors import ConfigError
from legion.exec.runner import run_subprocess
from legion.install import run_doctor, run_install
from legion.wt.engine import _read_wt_env, create_wt


def _init_git_repo(repo_dir: Path) -> None:
    repo_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "-C", str(repo_dir), "init", "-b", "main"], check=True, capture_output=True)
    subprocess.run(
        ["git", "-C", str(repo_dir), "config", "user.email", "test@example.com"],
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "-C", str(repo_dir), "config", "user.name", "Test User"],
        check=True,
        capture_output=True,
    )
    (repo_dir / "README.md").write_text("# test\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo_dir), "add", "README.md"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo_dir), "commit", "-m", "init"], check=True, capture_output=True)


def test_parse_paths_and_precedence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LEGION_SCRATCH_DIR", raising=False)
    global_scratch = tmp_path / "global-scratch"
    org_scratch = tmp_path / "org-scratch"
    repo_scratch = tmp_path / "repo-scratch"
    env_scratch = tmp_path / "env-scratch"
    cli_scratch = tmp_path / "cli-scratch"

    org_dir = tmp_path / "code" / "work"
    repo_dir = org_dir / "bigdata"
    other_repo = tmp_path / "code" / "personal" / "app"
    repo_dir.mkdir(parents=True)
    other_repo.mkdir(parents=True)

    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text(
        f"""
[paths]
scratch_dir = "{global_scratch}"

[paths.overrides]
"{org_dir}" = "{org_scratch}"
"{repo_dir}" = "{repo_scratch}"
""",
        encoding="utf-8",
    )

    cfg = load_config(cfg_path)
    assert cfg.paths.scratch_dir == global_scratch.resolve()

    # Global default for non-matching repo
    path, source = resolve_scratch_dir(cfg, repo_path=other_repo)
    assert (path, source) == (global_scratch.resolve(), "config")

    # Org-level override
    other_work = org_dir / "small"
    other_work.mkdir()
    path, source = resolve_scratch_dir(cfg, repo_path=other_work)
    assert (path, source) == (org_scratch.resolve(), "override")

    # Longest-prefix repo override beats org override
    path, source = resolve_scratch_dir(cfg, repo_path=repo_dir)
    assert (path, source) == (repo_scratch.resolve(), "override")

    # Env override beats config overrides
    monkeypatch.setenv("LEGION_SCRATCH_DIR", str(env_scratch))
    path, source = resolve_scratch_dir(cfg, repo_path=repo_dir)
    assert (path, source) == (env_scratch.resolve(), "env")

    # CLI override beats env
    path, source = resolve_scratch_dir(cfg, repo_path=repo_dir, cli_override=cli_scratch)
    assert (path, source) == (cli_scratch.resolve(), "cli")


def test_parse_paths_rejects_relative_path(tmp_path: Path) -> None:
    cfg_path = tmp_path / "bad.toml"
    cfg_path.write_text('[paths]\nscratch_dir = "relative/scratch"\n', encoding="utf-8")
    with pytest.raises(ConfigError, match="absolute path"):
        load_config(cfg_path)


def test_unset_falls_back_to_system_temp(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LEGION_SCRATCH_DIR", raising=False)
    path, source = resolve_scratch_dir(LegionConfig())
    assert source == "system_temp"
    assert path == Path(tempfile.gettempdir()).resolve()
    assert build_scratch_env(LegionConfig()) == {}


def test_worktree_inherits_main_repo_override_and_writes_wt_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("LEGION_SCRATCH_DIR", raising=False)
    org_dir = tmp_path / "code" / "goetics"
    repo_dir = org_dir / "demo"
    _init_git_repo(repo_dir)

    repo_scratch = tmp_path / "demo-scratch"
    cfg = LegionConfig(
        paths=PathsConfig(
            scratch_dir=(tmp_path / "default-scratch").resolve(),
            overrides={repo_dir.resolve(): repo_scratch.resolve()},
        )
    )

    scratch_env = build_scratch_env(cfg, repo_path=repo_dir)
    assert scratch_env["LEGION_SCRATCH_DIR"] == str(repo_scratch.resolve())
    assert scratch_env["TMPDIR"] == str((repo_scratch / "tmp").resolve())
    assert (repo_scratch / "tmp").is_dir()
    assert (repo_scratch / "handoffs").is_dir()
    assert (repo_scratch / "reviews").is_dir()

    wt_res = create_wt(stamp="s1", no_sync=True, cwd=repo_dir, scratch_env=scratch_env)
    wt_dir = Path(wt_res.wt_dir)
    assert wt_res.scratch_dir == str(repo_scratch.resolve())

    # Inside ../.wt/demo-s1, resolve_scratch_dir must still match the main repo override.
    resolved_from_wt, source = resolve_scratch_dir(cfg, repo_path=wt_dir)
    assert source == "override"
    assert resolved_from_wt == repo_scratch.resolve()

    env_map = _read_wt_env(wt_dir)
    assert env_map["LEGION_SCRATCH_DIR"] == str(repo_scratch.resolve())
    assert env_map["TMPDIR"] == str((repo_scratch / "tmp").resolve())


def test_install_config_scratch_and_doctor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("LEGION_SCRATCH_DIR", raising=False)
    cfg_path = tmp_path / "config.toml"
    scratch_path = tmp_path / "my-scratch"

    # Non-interactive fresh install without --scratch-dir leaves it unset
    res_unset = run_install(config_path=cfg_path, non_interactive=True)
    assert res_unset.wrote_config is True
    assert res_unset.scratch_dir is None
    assert load_config(cfg_path).paths.scratch_dir is None

    # Re-running install with --scratch-dir updates existing config.toml non-destructively
    res_set = run_install(config_path=cfg_path, non_interactive=True, scratch_dir=scratch_path)
    assert res_set.wrote_config is True
    assert res_set.scratch_dir == str(scratch_path.resolve())
    assert load_config(cfg_path).paths.scratch_dir == scratch_path.resolve()
    assert (scratch_path / "tmp").is_dir()

    # CLI `legion config scratch --json`
    rc = main(["--config", str(cfg_path), "config", "scratch", "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["scratch_dir"] == str(scratch_path.resolve())
    assert payload["source"] == "config"
    assert payload["tmp_dir"] == str((scratch_path / "tmp").resolve())

    # Doctor reports configured scratch dir cleanly
    diag = run_doctor(config_path=cfg_path)
    assert diag["ok"] is True
    assert diag["scratch"]["path"] == str(scratch_path.resolve())
    assert diag["scratch"]["source"] == "config"
    assert diag["scratch"]["writable"] is True


def test_run_subprocess_propagates_scratch_env(tmp_path: Path) -> None:
    scratch_root = tmp_path / "sub-scratch"
    cfg = LegionConfig(paths=PathsConfig(scratch_dir=scratch_root.resolve()))
    scratch_env = build_scratch_env(cfg)
    out_file = tmp_path / "env.json"

    res = run_subprocess(
        [
            sys.executable,
            "-c",
            (
                "import json, os, pathlib; "
                f"pathlib.Path({str(out_file)!r}).write_text("
                "json.dumps({'TMPDIR': os.environ.get('TMPDIR'), 'LEGION_SCRATCH_DIR': os.environ.get('LEGION_SCRATCH_DIR')}))"
            ),
        ],
        env={**os.environ, **scratch_env},
    )
    assert res.exit_code == 0
    recorded = json.loads(out_file.read_text(encoding="utf-8"))
    assert recorded["LEGION_SCRATCH_DIR"] == str(scratch_root.resolve())
    assert recorded["TMPDIR"] == str((scratch_root / "tmp").resolve())
