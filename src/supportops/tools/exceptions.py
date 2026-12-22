class ToolError(Exception):
    """Base exception for tool operations."""


class ToolExecutionError(ToolError):
    """Raised when a tool cannot complete its operation."""


class UnknownToolError(ToolError):
    """The requested tool is unavailable."""


class ToolValidationError(ToolError):
    """The tool arguments are invalid."""
