"""
EY MCP Gateway Server — Main Entry Point (stdio transport)
============================================================
This is the primary entry point for running the MCP server locally
via Claude Desktop, VS Code (Cline), or any stdio-based MCP client.

Usage:
    python -m src.server

Configuration (via environment variables or .env):
    EY_API_KEY      — Azure OpenAI API key (required)
    EY_ENDPOINT     — Azure OpenAI endpoint URL (required)
    EY_API_VERSION  — API version (default: 2024-08-01-preview)
"""

import asyncio
import logging
import sys

from src.config import get_config
from src.tools.mcp_tools import mcp, initialize_server

logger = logging.getLogger("ey_mcp")


async def main() -> None:
    """Initialize and run the MCP server."""
    config = get_config()
    config.validate()

    logger.info("=" * 70)
    logger.info("  EY Incubator Advanced MCP Gateway v%s", config.server_version)
    logger.info("  Transport: stdio")
    logger.info("  Server Name: %s", config.server_name)
    logger.info("=" * 70)

    # Initialize all components
    await initialize_server()

    logger.info("Starting MCP server (stdio transport)...")

    # Run the FastMCP server using stdio transport
    # This is the standard transport for Claude Desktop and VS Code Cline
    mcp.run(transport="stdio")


def run() -> None:
    """Synchronous entry point for console_scripts."""
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        logger.info("Server shutdown requested")
    except Exception as e:
        logger.error("Server startup failed: %s", e)
        sys.exit(1)


if __name__ == "__main__":
    run()
