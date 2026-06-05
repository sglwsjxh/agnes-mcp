"""Main entry point for the agnes-mcp server."""


def main() -> int | None:
    """Start the agnes-mcp MCP server."""
    from .config import AgnesSettings
    from .errors import ConfigError
    from .server import mcp

    try:
        AgnesSettings()
    except ConfigError as exc:
        print(f"Configuration error: {exc}")
        print("Make sure AGNES_API_KEY is set in .env or environment.")
        return 1

    mcp.run(transport="stdio")
    return None
