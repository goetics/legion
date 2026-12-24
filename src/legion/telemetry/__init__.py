"""Lock-free append-only JSONL telemetry logger."""

from legion.telemetry.logger import MAX_RECORD_BYTES, TelemetryLogger

__all__ = ["MAX_RECORD_BYTES", "TelemetryLogger"]
