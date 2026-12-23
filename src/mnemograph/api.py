"""Local, single-worker HTTP adapter; the caller owns the engine lifetime."""

import asyncio
import re
from dataclasses import asdict
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, Query, Request
from fastapi import Path as PathParam
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.routing import APIRoute
from pydantic import BaseModel

from . import DocumentRecord, MemoryEngine, RecallResult, StoreStats, ValidationError
from .contracts import Recall, Remember
from .ingestion import DirtyIndexError, GraphView
from .interfaces import Failure, Generation, Receipt, failure

STATIC = Path(__file__).with_name("static")
DocumentID = Annotated[int, PathParam(ge=1, le=2**63 - 1)]
MAX_BODY = 2_100_000
LOCAL_HOST = re.compile(
    r"(?:localhost|127\.0\.0\.1|\[::1\])(?::([0-9]{1,5}))?", re.IGNORECASE | re.ASCII
)


class Health(BaseModel):
    ready: bool
    dense_enabled: bool


def error_response(exc: Exception) -> JSONResponse:
    status, error = failure(exc)
    return JSONResponse(asdict(error), status_code=status)


class BodyTooLarge(Exception):
    pass


class LimitedRequest(Request):
    async def stream(self):
        size = 0
        async for chunk in super().stream():
            size += len(chunk)
            if size > MAX_BODY:
                raise BodyTooLarge
            yield chunk


class LocalRoute(APIRoute):
    def get_route_handler(self):
        handle = super().get_route_handler()

        async def bounded(request: Request):
            if request.method == "POST":
                if (
                    request.headers.get("content-type", "").split(";")[0].strip().lower()
                    != "application/json"
                ):
                    return error_response(ValidationError())
                request = LimitedRequest(request.scope, request.receive)
                # Cache only a bounded body; never time out a write midway through COMMIT.
                try:
                    await asyncio.wait_for(request.body(), timeout=15)
                except BodyTooLarge:
                    return JSONResponse(
                        asdict(Failure("too_large", "Request body exceeds byte limit.")), 413
                    )
                except asyncio.TimeoutError:
                    return JSONResponse(asdict(Failure("timeout", "Request timed out.")), 408)
                # Parse the cached body here so decoding failures don't bypass our error schema.
                try:
                    await request.json()
                except (ValueError, RecursionError):
                    return error_response(ValidationError())
            return await handle(request)

        return bounded


def create_app(engine: MemoryEngine) -> FastAPI:
    errors = {code: {"model": Failure} for code in (400, 404, 408, 409, 413, 422, 500, 503)}
    app = FastAPI(title="MnemoGraph", responses=errors, docs_url=None, redoc_url=None)
    app.router.route_class = LocalRoute

    @app.middleware("http")
    async def guard(request: Request, call_next):
        try:
            # Docker forwards the browser's loopback Host, not the container bind address.
            hosts = request.headers.getlist("host")
            host = LOCAL_HOST.fullmatch(hosts[0]) if len(hosts) == 1 else None
            if not host or (host[1] and not 1 <= int(host[1]) <= 65535):
                response = JSONResponse(asdict(Failure("invalid_host", "Invalid host.")), 400)
            else:
                response = await call_next(request)
        except Exception as exc:  # noqa: BLE001 - redact failures at the transport boundary
            response = error_response(exc)
        response.headers["Cache-Control"] = "no-store"
        response.headers["Content-Security-Policy"] = "default-src 'self'; frame-ancestors 'none'"
        return response

    @app.exception_handler(RequestValidationError)
    async def invalid(request: Request, exc: RequestValidationError):
        return error_response(ValidationError())

    @app.get("/health")
    def health() -> Health:
        if engine.indexes_dirty:
            raise DirtyIndexError()
        return Health(ready=True, dense_enabled=engine.dense_enabled)

    @app.get("/v1/stats")
    def stats() -> StoreStats:
        return engine.stats()

    @app.get("/v1/graph")
    def graph(limit: Annotated[int, Query(ge=1, le=100)] = 40) -> GraphView:
        return engine.get_graph(limit)

    @app.post("/v1/memories")
    def remember(body: Remember) -> Receipt:
        return body.apply(engine)

    @app.get("/v1/memories/{id}")
    def document(id: DocumentID) -> DocumentRecord:
        return engine.document_by_id(id)

    @app.delete("/v1/memories/{id}")
    def forget(id: DocumentID) -> Generation:
        return Generation(engine.forget_by_id(id))

    @app.post("/v1/recall")
    def recall(body: Recall) -> RecallResult:
        return body.apply(engine)

    @app.get("/", include_in_schema=False)
    def viewer():
        return FileResponse(STATIC / "index.html")

    @app.get("/viewer.js", include_in_schema=False)
    def script():
        return FileResponse(STATIC / "viewer.js")

    @app.get("/viewer.css", include_in_schema=False)
    def styles():
        return FileResponse(STATIC / "viewer.css")

    return app
