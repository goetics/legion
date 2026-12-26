"""Programmatic Gemini API access."""

from legion.gemini.client import (
    GeminiApiClient,
    GeminiApiResponse,
    GeminiRoutingMode,
    GeminiTelemetryEvent,
    GeminiTelemetryLogger,
    JsonHttpTransport,
    ProviderSurface,
)

__all__ = [
    "GeminiApiClient",
    "GeminiApiResponse",
    "GeminiRoutingMode",
    "GeminiTelemetryEvent",
    "GeminiTelemetryLogger",
    "JsonHttpTransport",
    "ProviderSurface",
]
