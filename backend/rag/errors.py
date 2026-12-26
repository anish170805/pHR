"""Decide whether a retrieval failure is worth retrying.

Only network/database outages are transient. Anything unrecognised (invalid
query, schema, configuration, auth, programming error) fails immediately.
"""

from __future__ import annotations

import re

import httpx
from weaviate import exceptions as weaviate_errors

_TRANSIENT_TYPES = (
    ConnectionError,
    TimeoutError,
    httpx.TransportError,
    weaviate_errors.WeaviateConnectionError,
    weaviate_errors.WeaviateTimeoutError,
    weaviate_errors.WeaviateStartUpError,
    weaviate_errors.WeaviateGRPCUnavailableError,
    weaviate_errors.WeaviateRetryError,
)
_TRANSIENT_STATUS = {408, 429, 500, 502, 503, 504}
# gRPC query failures carry their status only in the message.
_TRANSIENT_GRPC = re.compile(
    r"StatusCode\.(UNAVAILABLE|DEADLINE_EXCEEDED|RESOURCE_EXHAUSTED)"
    r"|failed after \d+ retries"
)


def is_transient(exc: BaseException) -> bool:
    """Check ``exc`` and the errors that caused it."""
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, _TRANSIENT_TYPES):
            return True
        if getattr(current, "status_code", None) in _TRANSIENT_STATUS:
            return True
        if isinstance(
            current, weaviate_errors.WeaviateQueryError
        ) and _TRANSIENT_GRPC.search(str(current)):
            return True
        current = current.__cause__ or current.__context__
    return False
