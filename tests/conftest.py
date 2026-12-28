from __future__ import annotations

from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def _isolate_xdg_config_and_secrets(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Keep offline tests hermetically isolated from host ~/.config/legion/ files."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "empty-xdg-config"))
    monkeypatch.delenv("LEGION_SECRETS_FILE", raising=False)


@pytest.fixture
def pi_catalog(monkeypatch: pytest.MonkeyPatch) -> None:
    """Provide only public catalog metadata. Never contact an inference service."""
    from legion.worker import pi_policy, pi_runtime

    rows = [
        {
            "id": m.id,
            "model_id": m.id,
            "tag": m.tag,
            "status": 0,
            "pricing": {"prompt": "0", "completion": "0"},
            "supported_parameters": [
                "tools",
                "max_tokens",
                "reasoning",
                "temperature",
                "top_p",
                "reasoning_effort",
            ],
            "context_length": m.context,
            "max_completion_tokens": m.max_output,
            "safety_retention": False,
            "supports_implicit_caching": False,
        }
        for m in pi_policy.MODELS
    ]

    def catalog(path: str) -> object:
        if path in {"/models", "/endpoints/zdr"}:
            return rows
        model_id = path.removeprefix("/models/").removesuffix("/endpoints")
        return {"id": model_id, "endpoints": [row for row in rows if row["id"] == model_id]}

    monkeypatch.setattr(pi_policy, "public_data", catalog)
    monkeypatch.setattr(
        pi_runtime,
        "probe",
        lambda repo=None: {
            provider: {
                m.id: [m.context, m.max_output]
                for m in pi_policy.MODELS + pi_policy.DIRECT_MODELS
                if m.provider == provider
            }
            for provider in ("openrouter", "groq")
        },
    )
