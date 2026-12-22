class ToolError(Exception):
    """Base exception for tool operations."""


class ToolExecutionError(ToolError):
    """Raised when a tool cannot complete its operation."""
