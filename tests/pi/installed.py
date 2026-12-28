"""Offline wheel bootstrap smoke test. Requires the locked npm tarballs in the cache."""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        env = {
            **os.environ,
            "UV_OFFLINE": "1",
            "XDG_CONFIG_HOME": str(directory / "config"),
            "PYTHONPATH": "",
            "PYTHONNOUSERSITE": "1",
        }

        def run(*args: str) -> str:
            return subprocess.run(
                args, cwd=directory, env=env, stdout=subprocess.PIPE, text=True, check=True
            ).stdout

        run("uv", "build", "--wheel", "--out-dir", tmp, str(root))
        run("uv", "venv", "--python", sys.executable, "venv")
        wheel = next(directory.glob("*.whl"))
        # The worker CLI intentionally lazy-loads DuckDB only for telemetry reports.
        run("uv", "pip", "install", "--no-deps", "--python", "venv/bin/python", str(wheel))
        cli = str(directory / "venv/bin/legion")
        options = (
            "--state-dir",
            str(directory / "state"),
            "worker",
            "models",
            "--offline",
            "--json",
            "--model",
            "legion_pi_glm",
            "--privacy",
            "public",
            "--kind",
            "CODE_REVIEW",
            "--author-provider",
            "openai",
        )
        before = json.loads(run(cli, *options))["models"][0]
        assert before["reason"] == "missing_sdk"
        assert not before["local_ready"]
        assert json.loads(run(cli, "worker", "install-pi", "--json"))["ready"]
        after = json.loads(run(cli, *options))["models"][0]
        assert after["local_ready"]
        assert after["catalog_reason"] == "catalog_unchecked"
        assert not after["eligible"]
        print("Wheel bootstrap and offline discovery passed.")


if __name__ == "__main__":
    main()
