"""Explicit installation and local-only checks for the packaged Pi runtime."""

import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

from legion.domain.errors import InvalidInputError

SDK = Path(__file__).resolve().with_name("pi")
PIN = "1.12.0"


def executable(name: str, repo: Path | None = None) -> str:
    path = shutil.which(name)
    if not path or not Path(path).is_absolute():
        raise InvalidInputError(f"missing_{name}")
    binary = Path(path).resolve()
    if repo and binary.is_relative_to(repo.resolve()):
        raise InvalidInputError(f"workspace_{name}")
    return str(binary)


def _lock() -> dict[str, Any]:
    packages: dict[str, Any] = json.loads((SDK / "package-lock.json").read_bytes())["packages"]
    dependencies = json.loads((SDK / "package.json").read_bytes())["dependencies"]
    if dependencies != packages[""]["dependencies"] or dependencies != {
        "@earendil-works/pi-agent-core": PIN,
        "@earendil-works/pi-ai": PIN,
    }:
        raise InvalidInputError("invalid_sdk_lock")
    for path, entry in packages.items():
        if path and (
            not path.startswith("node_modules/")
            or ".." in Path(path).parts
            or not entry["resolved"].startswith("https://registry.npmjs.org/")
            or not entry["integrity"].startswith("sha512-")
        ):
            raise InvalidInputError("invalid_sdk_lock")
    return packages


def _verify_tree() -> None:
    modules = SDK / "node_modules"
    if not modules.is_dir() or not all(
        (SDK / name).is_file()
        for name in ("runner.mjs", "probe.mjs", "quota.mjs", "opencode.mjs", "tools.mjs")
    ):
        raise InvalidInputError("missing_sdk")
    if modules.is_symlink() or any(
        path.is_symlink() for path in modules.rglob("*") if ".bin" not in path.parts
    ):
        raise InvalidInputError("untrusted_sdk")
    installed = json.loads((modules / ".package-lock.json").read_bytes())["packages"]
    locked = _lock()
    if installed.keys() - locked.keys():
        raise InvalidInputError("invalid_sdk_lock")
    for path, entry in locked.items():
        if not path:
            continue
        if entry.get("optional") and path not in installed:
            continue
        manifest = json.loads((SDK / path / "package.json").read_bytes())
        if manifest["version"] != entry["version"] or installed[path]["integrity"] != entry["integrity"]:
            raise InvalidInputError("invalid_sdk_lock")


def probe(repo: Path | None = None) -> dict[str, Any]:
    """Inspect the same SDK and executable as launch. Never install on demand."""
    node = executable("node", repo)
    try:
        _verify_tree()
        result = subprocess.run(
            [node, "--no-global-search-paths", "--no-warnings", str(SDK / "probe.mjs")],
            cwd=SDK,
            env={"PATH": "/usr/bin:/bin"},
            capture_output=True,
            timeout=10,
            check=True,
        )
        data: dict[str, Any] = json.loads(result.stdout)
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as exc:
        raise InvalidInputError("incompatible_sdk") from exc
    return data


def install(*, online: bool) -> None:
    """Run only on explicit operator request in a trusted, dedicated installation."""
    _lock()
    npm = executable("npm")
    node = executable("node")
    env = {"HOME": str(Path.home()), "PATH": f"{Path(node).parent}:/usr/bin:/bin"}
    if os.environ.get("NPM_CONFIG_CACHE"):
        env["NPM_CONFIG_CACHE"] = os.environ["NPM_CONFIG_CACHE"]
    args = [
        npm,
        "ci",
        "--prefix",
        str(SDK),
        "--ignore-scripts",
        "--no-audit",
        "--no-fund",
        "--userconfig=/dev/null",
        "--globalconfig=/dev/null/npmrc",
        "--registry=https://registry.npmjs.org/",
    ]
    if not online:
        args.append("--offline")
    try:
        subprocess.run(args, cwd=SDK, env=env, check=True, timeout=300, stdout=subprocess.DEVNULL)
    except (OSError, subprocess.SubprocessError) as exc:
        raise InvalidInputError("Pi SDK bootstrap failed") from exc
    probe()
