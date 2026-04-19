"""
EY MCP Gateway Server — SSE Transport (HTTP)
==============================================
Entry point for running the MCP server over HTTP with Server-Sent Events.
Used for connecting custom web applications (Node.js, Next.js dashboards).

Usage:
    python -m src.server_sse

Or with custom host/port:
    EY_SSE_HOST=0.0.0.0 EY_SSE_PORT=8000 python -m src.server_sse

Integration (Node.js):
    const transport = new SSEClientTransport(new URL("http://localhost:8000/sse"));
    const client = new Client({ name: "ey-web-app", version: "1.0.0" });
    await client.connect(transport);
"""

import os
import asyncio
import logging

from src.config import get_config
from src.tools.mcp_tools import mcp, initialize_server

logger = logging.getLogger("ey_mcp.sse")


async def main() -> None:
    """Initialize and run the MCP server with SSE transport."""
    config = get_config()
    config.validate()

    host = os.getenv("EY_SSE_HOST", "0.0.0.0")
    port = int(os.getenv("EY_SSE_PORT", "8000"))

    logger.info("=" * 70)
    logger.info("  EY Incubator Advanced MCP Gateway v%s", config.server_version)
    logger.info("  Transport: SSE (HTTP)")
    logger.info("  Server Name: %s", config.server_name)
    logger.info("  Listening: http://%s:%d", host, port)
    logger.info("  SSE Endpoint: http://%s:%d/sse", host, port)
    logger.info("=" * 70)

    # Initialize all components
    await initialize_server()

    logger.info("Starting MCP server (SSE transport)...")

    # Run with SSE transport
    mcp.run(transport="sse", host=host, port=port)


def run() -> None:
    """Synchronous entry point."""
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        logger.info("Server shutdown requested")
    except Exception as e:
        logger.error("Server startup failed: %s", e)
        raise


if __name__ == "__main__":
    run()
