"""Trusted client wrapper. The backend passes employee_id from the verified JWT.

Manual test: python backend/mcp/client.py E102
"""

import asyncio
import json
import os
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

SERVER = Path(__file__).with_name("server.py")


async def call_tool(employee_id: str, tool: str, args: dict | None = None) -> dict:
    """Run one tool over stdio. `args` come from the model, `employee_id` never does."""
    params = StdioServerParameters(
        command=sys.executable,
        args=[str(SERVER)],
        env={**os.environ, "MCP_TRANSPORT": "stdio"},
    )
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            result = await session.call_tool(
                tool, args or {}, meta={"employee_id": employee_id}
            )
    if result.isError:  # schema validation failure
        return {"tool": tool, "ok": False, "data": None, "error_code": "INVALID_ARGUMENT"}
    return json.loads(result.content[0].text)


async def main(employee_id: str) -> None:
    for tool, args in (
        ("get_my_profile", {}),
        ("get_my_leave_balance", {}),
        ("get_my_leave_history", {"limit": 3}),
        ("get_employee_leave_balance", {"employee_id": "E103"}),
    ):
        print(json.dumps(await call_tool(employee_id, tool, args), indent=2))


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1] if len(sys.argv) > 1 else "E102"))
