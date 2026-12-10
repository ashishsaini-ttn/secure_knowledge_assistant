"""MCP server. The team comes from the API key, never from the tool arguments.

Stdio (Claude Desktop): set API_KEY to hr_key, finance_key, or general_key.
HTTP: send the same value in the X-API-Key header to /mcp.
"""

import contextvars
import os

from mcp.server.fastmcp import FastMCP

from app.auth import team_from_key
from app.config import chunk_mode, docs_dir
from app.index import KnowledgeBase
from app.service import get_document_section as read_section
from app.service import list_sources as read_sources
from app.service import search_knowledge as run_search

mcp = FastMCP("secure-knowledge-assistant", stateless_http=True, json_response=True)
_kb: KnowledgeBase | None = None
_request_key: contextvars.ContextVar[str | None] = contextvars.ContextVar("request_key", default=None)


def get_kb() -> KnowledgeBase:
    global _kb
    if _kb is None:
        _kb = KnowledgeBase(docs_dir(), chunk_mode())
    return _kb


def set_request_key(api_key: str | None) -> None:
    _request_key.set(api_key)


def _team() -> str:
    api_key = _request_key.get() or os.environ.get("API_KEY")
    team = team_from_key(api_key)
    if team is None:
        raise PermissionError("Unauthorized")
    return team


@mcp.tool(name="search_knowledge")
def search_knowledge(query: str) -> str:
    """Search policy sections the caller's team is allowed to read."""
    import json

    try:
        payload = run_search(get_kb(), _team(), query)
    except PermissionError:
        return json.dumps({"message": "Unauthorized"})
    return json.dumps(payload)


@mcp.tool(name="get_document_section")
def get_document_section(doc_id: str, section: str) -> str:
    """Read one section. A hidden document looks the same as a missing one."""
    import json

    try:
        payload = read_section(get_kb(), _team(), doc_id, section)
    except PermissionError:
        return json.dumps({"message": "Unauthorized"})
    return json.dumps(payload)


@mcp.tool(name="list_sources")
def list_sources() -> str:
    """List documents the caller's team is allowed to see. Latest version only."""
    import json

    try:
        payload = read_sources(get_kb(), _team())
    except PermissionError:
        return json.dumps({"message": "Unauthorized"})
    return json.dumps(payload)


def main() -> None:
    mcp.run()


if __name__ == "__main__":
    main()
