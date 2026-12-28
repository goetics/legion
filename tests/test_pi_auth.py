import json
import subprocess
from pathlib import Path

import pytest

from legion.config import load_config
from legion.domain.errors import ConfigError
from legion.worker import pi_policy


def test_auth_configuration(tmp_path):
    config = tmp_path / "config.toml"
    config.write_text('[pi]\nauth = "pi"\n')
    assert load_config(config).pi_auth == "pi"
    config.write_text('[pi]\nauth = "invalid"\n')
    with pytest.raises(ConfigError):
        load_config(config)


@pytest.mark.parametrize(
    ("provider", "status", "code", "expected"),
    [
        ("openrouter", "ready", 0, "fixture-key"),
        ("groq", "ready", 0, None),
        ("openrouter", "invalid", 0, None),
        ("openrouter", "ready", 1, None),
    ],
)
def test_pi_auth(tmp_path, monkeypatch, provider, status, code, expected):
    monkeypatch.setattr(pi_policy.shutil, "which", lambda name: "/usr/bin/pi")

    def command(argv, **options):
        assert argv[1:] == [
            "auth",
            "check",
            "--provider",
            "openrouter",
            "--no-refresh",
            "--json",
            "--credentials",
        ]
        assert options["cwd"] == tmp_path
        assert options["env"] == {"HOME": str(Path.home()), "PATH": "/usr/bin:/bin"}
        assert options["timeout"] == 10
        assert options["stdin"] == subprocess.DEVNULL
        assert options["stdout"] == subprocess.PIPE
        assert options["stderr"] == subprocess.DEVNULL
        output = json.dumps({"status": status, "provider": provider, "credentials": "fixture-key"})
        return subprocess.CompletedProcess(argv, code, output.encode())

    monkeypatch.setattr(pi_policy.subprocess, "run", command)
    assert pi_policy.pi_auth(tmp_path) == expected


def test_preflight_failure_is_not_masked():
    from legion.worker.usage import parse_worker_output

    result = parse_worker_output(
        "pi",
        json.dumps(
            {"runner": "pi-runner", "error": "authentication", "usage": {}, "requests": 0, "http_status": 401}
        ),
    )
    assert result.usage is None
    assert result.diagnostics is not None
    assert result.diagnostics["error"] == "authentication"
    assert result.diagnostics["requests"] == 0
