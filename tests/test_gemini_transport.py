import json
import os
from pathlib import Path

import pytest

from legion.config import load_config
from legion.decisions import DecisionAuthError, DecisionSchemaError, DecisionTransportError, SensitivityError
from legion.domain.errors import EXIT_NO_ELIGIBLE_PROVIDER, ConfigError
from legion.domain.models import Sensitivity
from legion.gemini import GeminiApiClient

MODEL = "google/gemini-3.8-flash"
DIRECT = "https://generativelanguage.googleapis.com/v1beta/models/gemini-3.8-flash:generateContent"
FALLBACK = "https://openrouter.ai/api/v1/chat/completions"
SCHEMA = {"type": "object", "properties": {"answer": {"type": "string"}}}
REQUEST = {
    "model": MODEL,
    "prompt": "private prompt",
    "response_schema": SCHEMA,
    "schema_name": "answer",
    "thinking_effort": "xhigh",
    "max_tokens": 256,
}
TEXT = '{"answer":"private response"}'
GOOGLE_RESPONSE = {
    "modelVersion": "gemini-3.8-flash-001",
    "candidates": [{"content": {"parts": [{"text": TEXT}]}}],
    "usageMetadata": {"promptTokenCount": 12, "candidatesTokenCount": 7},
}
ROUTER_RESPONSE = {
    "model": MODEL,
    "choices": [{"message": {"content": TEXT}}],
    "usage": {"prompt_tokens": 13, "completion_tokens": 8},
}


class Transport:
    def __init__(self, *results):
        self.results = iter(results)
        self.calls = []

    def post_json(self, url, *, headers, payload, timeout_sec):
        self.calls.append((url, headers, payload))
        result = next(self.results)
        if isinstance(result, Exception):
            raise result
        return result


@pytest.fixture(autouse=True)
def configure(monkeypatch, tmp_path):
    monkeypatch.delenv("GEMINI_API_ROUTING_MODE", raising=False)
    monkeypatch.delenv("LEGION_CONFIG", raising=False)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    monkeypatch.setenv("GEMINI_API_KEY", "secret-google")
    monkeypatch.setenv("GOOGLE_API_KEY", "secondary-google")
    monkeypatch.setenv("LEGION_OPENROUTER_API_KEY", "secret-router")
    monkeypatch.setenv("OPENROUTER_API_KEY", "secondary-router")


def test_config_precedence(tmp_path: Path, monkeypatch):
    path = tmp_path / "config.toml"
    path.write_text('[gemini]\nrouting_mode = "direct_only"\n')
    assert load_config(path).gemini_routing_mode == "direct_only"
    monkeypatch.setenv("GEMINI_API_ROUTING_MODE", "openrouter_only")
    assert load_config(path).gemini_routing_mode == "openrouter_only"
    monkeypatch.delenv("GEMINI_API_ROUTING_MODE")
    path.write_text("")
    assert load_config(path).gemini_routing_mode == "direct_first"


@pytest.mark.parametrize("value", ['"DIRECT_FIRST"', '"direct_only "', '""', "true", "42", "[]"])
def test_invalid_config(tmp_path: Path, value):
    path = tmp_path / "config.toml"
    path.write_text(f"[gemini]\nrouting_mode = {value}\n")
    with pytest.raises(ConfigError):
        load_config(path)


@pytest.mark.parametrize("value", ["", "direct", " direct_first"])
def test_invalid_env(monkeypatch, value):
    monkeypatch.setenv("GEMINI_API_ROUTING_MODE", value)
    with pytest.raises(ConfigError):
        load_config()


def test_direct_generation(tmp_path: Path):
    transport = Transport((200, json.dumps(GOOGLE_RESPONSE)))
    path = tmp_path / "gemini.jsonl"
    result = GeminiApiClient(transport=transport, telemetry_path=path, route_id="review").generate(**REQUEST)
    assert result.text == TEXT
    assert result.provider_surface == "google_direct"
    assert result.failover_reason is None
    [(url, headers, payload)] = transport.calls
    assert url == DIRECT
    assert headers["x-goog-api-key"] == "secret-google"
    assert payload == {
        "contents": [{"role": "user", "parts": [{"text": REQUEST["prompt"]}]}],
        "generationConfig": {
            "responseMimeType": "application/json",
            "responseSchema": SCHEMA,
            "thinkingConfig": {"thinkingLevel": "xhigh"},
            "maxOutputTokens": 256,
        },
    }
    record = json.loads(path.read_text())
    assert record["route_id"] == "review"
    assert record["provider_surface"] == "google_direct"
    assert record["model_version_id"] == "gemini-3.8-flash-001"
    assert record["failover_reason"] is None
    assert (record["input_tokens"], record["output_tokens"]) == (12, 7)
    assert record["timestamp_utc"].endswith("Z")
    assert record["latency_ms"] >= 0
    assert record["outcome"] == "ok"
    assert record["error_code"] is None
    assert "secret" not in path.read_text()
    assert "private" not in path.read_text()


@pytest.mark.parametrize(
    ("failure", "reason"),
    [
        ((429, ""), "google_rate_limited"),
        ((402, ""), "google_http_402"),
        ((503, ""), "google_http_503"),
        ((500, ""), "google_http_500"),
        ((404, ""), "google_model_not_offered"),
        ((422, '{"error":{"message":"This model is not offered"}}'), "google_model_not_offered"),
        ((429, '{"error":{"status":"RESOURCE_EXHAUSTED"}}'), "google_resource_exhausted"),
        ((409, '{"error":{"status":"RESOURCE_EXHAUSTED"}}'), "google_resource_exhausted"),
        (TimeoutError(), "google_timeout"),
        (ConnectionError(), "google_transport_error"),
        (None, "missing_google_api_key"),
    ],
)
def test_failover(monkeypatch, tmp_path: Path, failure, reason):
    results = [(200, json.dumps(ROUTER_RESPONSE))]
    if failure is None:
        monkeypatch.delenv("GEMINI_API_KEY")
        monkeypatch.delenv("GOOGLE_API_KEY")
    else:
        results.insert(0, failure)
    transport = Transport(*results)
    path = tmp_path / "gemini.jsonl"
    result = GeminiApiClient(transport=transport, telemetry_path=path).generate(**REQUEST)
    assert result.provider_surface == "openrouter_fallback"
    assert result.failover_reason == reason
    assert [call[0] for call in transport.calls] == ([DIRECT, FALLBACK] if failure else [FALLBACK])
    _, headers, payload = transport.calls[-1]
    assert headers["Authorization"] == "Bearer secret-router"
    assert payload == {
        "model": MODEL,
        "messages": [{"role": "user", "content": REQUEST["prompt"]}],
        "provider": {"data_collection": "deny", "require_parameters": True},
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "answer", "strict": True, "schema": SCHEMA},
        },
        "reasoning": {"effort": "xhigh"},
        "max_tokens": 256,
    }
    record = json.loads(path.read_text())
    assert record["provider_surface"] == result.provider_surface
    assert record["model_version_id"] == MODEL
    assert record["failover_reason"] == reason
    assert (record["input_tokens"], record["output_tokens"]) == (13, 8)
    assert "secret" not in path.read_text()
    assert "private" not in path.read_text()


@pytest.mark.parametrize(
    ("status", "body", "error"),
    [
        (400, '{"error":{"status":"RESOURCE_EXHAUSTED"}}', DecisionTransportError),
        (401, "", DecisionAuthError),
        (403, "", DecisionAuthError),
        (418, "", DecisionTransportError),
        (200, "invalid JSON", DecisionSchemaError),
        (200, "{}", DecisionSchemaError),
        (200, '{"candidates":[{"content":{"parts":[{"text":"invalid"}]}}]}', DecisionSchemaError),
    ],
)
def test_no_failover(status, body, error):
    transport = Transport((status, body))
    with pytest.raises(error):
        GeminiApiClient(transport=transport).generate(**REQUEST)
    assert [call[0] for call in transport.calls] == [DIRECT]


def test_modes(monkeypatch, tmp_path: Path):
    path = tmp_path / "config.toml"
    path.write_text('[gemini]\nrouting_mode = "direct_only"')
    monkeypatch.setenv("LEGION_CONFIG", str(path))
    transport = Transport((503, ""), (200, json.dumps(ROUTER_RESPONSE)))
    client = GeminiApiClient(transport=transport)
    with pytest.raises(DecisionTransportError):
        client.generate(**REQUEST)
    monkeypatch.setenv("GEMINI_API_ROUTING_MODE", "openrouter_only")
    monkeypatch.delenv("LEGION_OPENROUTER_API_KEY")
    result = client.generate(model=MODEL, prompt="plain")
    assert result.failover_reason is None
    assert [call[0] for call in transport.calls] == [DIRECT, FALLBACK]
    assert transport.calls[1][1]["Authorization"] == "Bearer secondary-router"
    assert transport.calls[1][2]["provider"] == {"data_collection": "deny"}
    assert "response_format" not in transport.calls[1][2]


@pytest.mark.parametrize("mode", ["direct_first", "direct_only", "openrouter_only"])
def test_local_only(monkeypatch, mode):
    class NoKeys(dict):
        def get(self, key, default=None):
            assert not key.endswith("_API_KEY")
            return super().get(key, default)

    transport = Transport()
    client = GeminiApiClient(transport=transport, routing_mode=mode)
    monkeypatch.setattr(os, "environ", NoKeys(os.environ))
    with pytest.raises(SensitivityError) as exc:
        client.generate(**REQUEST, sensitivity=Sensitivity.LOCAL_ONLY)
    assert exc.value.exit_code == EXIT_NO_ELIGIBLE_PROVIDER
    assert exc.value.error_code == "SENSITIVITY_VIOLATION"
    locked = GeminiApiClient(transport=transport, routing_mode=mode, sensitivity="local_only")
    with pytest.raises(SensitivityError):
        locked.generate(**REQUEST, sensitivity=Sensitivity.NONSENSITIVE)
    assert not transport.calls


def test_secrets_env_default_fallback_and_env_precedence(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("LEGION_OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)

    xdg_cfg = tmp_path / "xdg"
    secrets_file = xdg_cfg / "legion" / "secrets.env"
    secrets_file.parent.mkdir(parents=True)
    secrets_file.write_text(
        "# comment\nexport GEMINI_API_KEY=\"file-gemini-key\"\nOPENROUTER_API_KEY='file-or-key'\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("XDG_CONFIG_HOME", str(xdg_cfg))

    transport = Transport((200, json.dumps(GOOGLE_RESPONSE)))
    client = GeminiApiClient(transport=transport, routing_mode="direct_first")
    resp = client.generate(**REQUEST)
    assert resp.provider_surface == "google_direct"
    assert transport.calls[0][1]["x-goog-api-key"] == "file-gemini-key"
    # Must not leak secrets into process environment.
    assert "GEMINI_API_KEY" not in os.environ

    # Process env overrides secrets.env.
    monkeypatch.setenv("GEMINI_API_KEY", "env-gemini-key")
    transport2 = Transport((200, json.dumps(GOOGLE_RESPONSE)))
    GeminiApiClient(transport=transport2, routing_mode="direct_first").generate(**REQUEST)
    assert transport2.calls[0][1]["x-goog-api-key"] == "env-gemini-key"

    # LEGION_SECRETS_FILE overrides XDG default path.
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    custom = tmp_path / "custom.env"
    custom.write_text("GEMINI_API_KEY=custom-key\n", encoding="utf-8")
    monkeypatch.setenv("LEGION_SECRETS_FILE", str(custom))
    transport3 = Transport((200, json.dumps(GOOGLE_RESPONSE)))
    GeminiApiClient(transport=transport3, routing_mode="direct_first").generate(**REQUEST)
    assert transport3.calls[0][1]["x-goog-api-key"] == "custom-key"
