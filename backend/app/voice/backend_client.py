"""SSE client for the internal agent endpoint."""

from __future__ import annotations

import json
from typing import AsyncIterator

import httpx


class BackendError(Exception):
    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


_STATUS_CODES = {
    401: "UNAUTHENTICATED", 404: "NOT_FOUND", 422: "VALIDATION_ERROR",
    429: "RATE_LIMITED", 503: "UPSTREAM_UNAVAILABLE",
}


class BackendClient:
    def __init__(
        self,
        base_url: str,
        token: str,
        timeout: float,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._client = httpx.AsyncClient(
            base_url=base_url,
            headers={"Authorization": f"Bearer {token}"},
            timeout=httpx.Timeout(timeout + 5, connect=5),
            transport=transport,
        )

    async def invoke(self, payload: dict) -> AsyncIterator[tuple[str, dict]]:
        """Yield (event, data). Closing the generator cancels the backend turn."""
        try:
            async with self._client.stream(
                "POST", "/internal/agent/invoke", json=payload
            ) as response:
                if response.status_code != 200:
                    raise BackendError(
                        _STATUS_CODES.get(response.status_code, "INTERNAL")
                    )
                event = "message"
                async for line in response.aiter_lines():
                    if line.startswith("event:"):
                        event = line[6:].strip()
                    elif line.startswith("data:"):
                        data = json.loads(line[5:])
                        if event == "error":
                            raise BackendError(data["error"]["code"])
                        yield event, data
        except (httpx.HTTPError, ValueError, KeyError):
            raise BackendError("UPSTREAM_UNAVAILABLE") from None

    async def aclose(self) -> None:
        await self._client.aclose()
