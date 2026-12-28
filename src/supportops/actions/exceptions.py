class ActionError(Exception):
    """Base exception for action processing errors."""


class ActionNotFoundError(ActionError):
    """The requested action was not found."""


class ActionPermissionError(ActionError):
    """The user is not authorized to perform the action."""


class ActionExpiredError(ActionError):
    """The action has expired."""


class ActionConflictError(ActionError):
    """The requested operation conflicts with the current action state."""


class ActionStorageError(ActionError):
    """An error occurred while accessing action storage."""
