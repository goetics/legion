"""Lock-free append-only JSONL telemetry logger and lazy DuckDB reporter."""

from legion.telemetry.logger import MAX_RECORD_BYTES, TelemetryLogger
from legion.telemetry.reporter import (
    ReportResult,
    SliceMetrics,
    WeeklyBurnMetrics,
    generate_report,
    parse_since_window,
)

__all__ = [
    "MAX_RECORD_BYTES",
    "ReportResult",
    "SliceMetrics",
    "TelemetryLogger",
    "WeeklyBurnMetrics",
    "generate_report",
    "parse_since_window",
]
