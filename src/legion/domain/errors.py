"""Typed domain errors and CLI exit codes."""

from __future__ import annotations

from typing import Any

EXIT_OK = 0
EXIT_POLICY_VIOLATION = 1
EXIT_INVALID_INPUT = 2
EXIT_NO_ELIGIBLE_PROVIDER = 3
EXIT_QUOTA_UNAVAILABLE = 4
EXIT_STORAGE_ERROR = 5
EXIT_EXEC_FAILED = 6
EXIT_BINARY_NOT_FOUND = 127


class LegionError(Exception):
    """Base error with deterministic CLI exit code and machine-readable code."""

    exit_code: int = EXIT_STORAGE_ERROR
    error_code: str = "LEGION_ERROR"

    def __init__(self, message: str, *, error_code: str | None = None) -> None:
        super().__init__(message)
        if error_code is not None:
            self.error_code = error_code


class WorktreePolicyError(LegionError):
    exit_code = EXIT_POLICY_VIOLATION
    error_code = "WORKTREE_POLICY_VIOLATION"

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.details = details


class InvalidInputError(LegionError):
    exit_code = EXIT_INVALID_INPUT
    error_code = "INVALID_INPUT"


class ConfigError(InvalidInputError):
    error_code = "INVALID_CONFIG"


class ExecPolicyError(InvalidInputError):
    error_code = "EXEC_POLICY_VIOLATION"


class NoEligibleProviderError(LegionError):
    exit_code = EXIT_NO_ELIGIBLE_PROVIDER
    error_code = "NO_ELIGIBLE_PROVIDER"


class QuotaUnavailableError(LegionError):
    exit_code = EXIT_QUOTA_UNAVAILABLE
    error_code = "QUOTA_UNAVAILABLE"


class QuotaPollError(QuotaUnavailableError):
    error_code = "QUOTA_POLL_FAILED"


class QuotaParseError(QuotaPollError):
    error_code = "QUOTA_PARSE_FAILED"


class StorageError(LegionError):
    exit_code = EXIT_STORAGE_ERROR
    error_code = "STORAGE_ERROR"


class RunnerBinaryNotFoundError(LegionError):
    exit_code = EXIT_BINARY_NOT_FOUND
    error_code = "RUNNER_BINARY_NOT_FOUND"
