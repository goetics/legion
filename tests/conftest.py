from __future__ import annotations

from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def _isolate_xdg_config_and_secrets(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Keep offline tests hermetically isolated from host ~/.config/legion/ files."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "empty-xdg-config"))
    monkeypatch.delenv("LEGION_SECRETS_FILE", raising=False)
