"""Scripted official MCP client, not an LLM. Uses only a temporary local database."""

import asyncio
import sys
from contextlib import asynccontextmanager
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


@asynccontextmanager
async def session(path: Path):
    params = StdioServerParameters(
        command=sys.executable, args=["-m", "mnemograph.cli", "--db", str(path), "mcp"]
    )
    async with (
        stdio_client(params) as streams,
        ClientSession(*streams, read_timeout_seconds=timedelta(seconds=30)) as client,
    ):
        info = await client.initialize()
        tools = await client.list_tools()
        print(info.serverInfo.name, info.protocolVersion, [tool.name for tool in tools.tools])
        yield client


async def demo(path: Path):
    note = {
        "source_key": "decision/17",
        "text": "Beacon uses Redis. Cache entries expire after 90 seconds.",
    }
    async with session(path) as first:
        saved = await first.call_tool("remember", note)
        if saved.isError:
            raise RuntimeError(saved.content)
        print("Session 1 stored:", saved.structuredContent)

    # The first stdio subprocess and its engine have terminated.
    async with session(path) as second:
        result = await second.call_tool("recall", {"query": "Beacon cache", "mode": "lexical"})
        if result.isError:
            raise RuntimeError(result.content)
        hit = result.structuredContent["hits"][0]
        if hit["source_key"] != note["source_key"] or hit["text"] != note["text"]:
            raise RuntimeError("Unexpected citation")
        print("Session 2 retrieved:", hit["source_key"], hit["chunk_id"], hit["text"])


if __name__ == "__main__":
    with TemporaryDirectory() as directory:
        asyncio.run(demo(Path(directory) / "demo.db"))
