from contextlib import asynccontextmanager

from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from app.audit import log_call
from app.auth import team_from_key
from app.config import chunk_mode, docs_dir
from app.index import KnowledgeBase
from app.mcp_server import mcp, set_request_key
from app.service import ask, get_document_section, list_sources, search_knowledge


class ApiKeyGate:
    """Reject MCP calls that do not carry a live API key. Pure ASGI so the key stays in context."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http" and scope.get("path", "").startswith("/mcp"):
            headers = {
                key.decode("latin1").lower(): value.decode("latin1")
                for key, value in scope.get("headers", [])
            }
            if team_from_key(headers.get("x-api-key")) is None:
                log_call("anonymous", "mcp", "", "unauthorized")
                response = JSONResponse({"detail": "Unauthorized"}, status_code=401)
                await response(scope, receive, send)
                return
            set_request_key(headers.get("x-api-key"))
        await self.app(scope, receive, send)


class AskBody(BaseModel):
    question: str = Field(min_length=1)


class SearchBody(BaseModel):
    query: str = Field(min_length=1)


class SectionBody(BaseModel):
    doc_id: str = Field(min_length=1)
    section: str = Field(min_length=1)


def _team(api_key: str | None, tool: str) -> str:
    team = team_from_key(api_key)
    if team is None:
        log_call("anonymous", tool, "", "unauthorized")
        raise HTTPException(status_code=401, detail="Unauthorized")
    return team


def create_app(kb: KnowledgeBase | None = None) -> FastAPI:
    mcp_app = mcp.streamable_http_app()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        async with mcp.session_manager.run():
            yield

    app = FastAPI(title="Secure Knowledge Assistant", lifespan=lifespan)
    app.state.kb = kb or KnowledgeBase(docs_dir(), chunk_mode())
    app.add_middleware(ApiKeyGate)

    @app.get("/health")
    def health():
        return {"status": "ok", "chunks": len(app.state.kb.chunks)}

    @app.post("/ask")
    def ask_route(body: AskBody, x_api_key: str | None = Header(default=None)):
        team = _team(x_api_key, "ask")
        return ask(app.state.kb, team, body.question)

    @app.post("/tools/search_knowledge")
    def search_route(body: SearchBody, x_api_key: str | None = Header(default=None)):
        team = _team(x_api_key, "search_knowledge")
        return search_knowledge(app.state.kb, team, body.query)

    @app.post("/tools/get_document_section")
    def section_route(body: SectionBody, x_api_key: str | None = Header(default=None)):
        team = _team(x_api_key, "get_document_section")
        return get_document_section(app.state.kb, team, body.doc_id, body.section)

    @app.post("/tools/list_sources")
    def sources_route(x_api_key: str | None = Header(default=None)):
        team = _team(x_api_key, "list_sources")
        return list_sources(app.state.kb, team)

    # Mount after the API routes so /ask is not swallowed by the MCP app.
    app.mount("/", mcp_app)
    return app
