class LLMError(Exception):
    """Base exception for LLM operations."""


class LLMRequestError(LLMError):
    """Raised when an LLM API request fails."""


class LLMResponseError(LLMError):
    """Raised when an LLM response cannot be processed."""


class LLMIncompleteResponseError(LLMResponseError):
    """Raised when an LLM incomplete response cannot be processed."""


class LLMRefusalError(LLMResponseError):
    """Raised when an LLM refusal response cannot be processed."""
