"""Core exception hierarchy for IotaBot."""

from __future__ import annotations


class IotaBotError(Exception):
    """Base exception for all IotaBot errors."""


class ConfigError(IotaBotError):
    """Raised when configuration is invalid or incomplete."""


class AuthorizationError(IotaBotError):
    """Raised when a caller is not permitted to perform an action."""


class ToolError(IotaBotError):
    """Raised when a tool invocation fails."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "tool_error",
        outcome_unknown: bool = False,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.outcome_unknown = outcome_unknown


class ModelError(IotaBotError):
    """Raised when an upstream model request fails."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        retryable: bool = False,
        context_overflow: bool = False,
        retry_after: float | None = None,
        partial_output: bool = False,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.retryable = retryable
        self.context_overflow = context_overflow
        self.retry_after = retry_after
        self.partial_output = partial_output


class ContextLimitError(IotaBotError):
    """Raised when required prompt, tools, and input exceed the model input budget."""


class SessionBusyError(IotaBotError):
    """Raised when a session operation cannot proceed while a run is active."""


class PluginError(IotaBotError):
    """Raised when a plugin fails to load or register."""
