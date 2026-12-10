class EmbeddingError(Exception):
    """Base exception for embedding operations."""


class EmbeddingRequestError(EmbeddingError):
    """Raised when an embedding API request fails."""


class EmbeddingResponseError(EmbeddingError):
    """Raised when an embedding API returns an invalid response."""
