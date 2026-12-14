"""Error taxonomy.

Every error carries a stable ``code`` and says whether a retry can help (``retryable``). Callers that degrade on purpose
(for example the query translator, which falls back to the original question) catch ``ProviderError`` and record the
message. Everything else propagates: a bad configuration or an index built with another embedder must stop the run.
"""

from __future__ import annotations


class RagError(Exception):
    """Base class. ``hint`` names the way out, when there is one."""

    code = "rag_error"
    retryable = False

    def __init__(self, message: str, *, hint: str = "") -> None:
        super().__init__(message)
        self.hint = hint

    def __str__(self) -> str:
        message = super().__str__()
        return f"{message} ({self.hint})" if self.hint else message


class ConfigError(RagError):
    """A setting is missing or has a bad value. Raised at startup, never silently defaulted."""

    code = "config_error"


class IngestionError(RagError):
    """A paper bundle is incomplete or unreadable."""

    code = "ingestion_error"


class StoreError(RagError):
    """The database refused an operation."""

    code = "store_error"
    retryable = True


class IndexMismatchError(RagError):
    """The index was built with another embedder, vector width or pipeline than the one now configured.

    Vectors from different models are not comparable, so searching would return wrong answers without any error.
    The store fails closed instead.
    """

    code = "index_mismatch"


class ProviderError(RagError):
    """An external provider (claude -p, Jev, Exa, the embedder) failed or returned nothing usable."""

    code = "provider_error"
    retryable = True


class BudgetExceededError(RagError):
    """The Claude token budget for one question is used up. A retry in the same run cannot help."""

    code = "budget_exceeded"
