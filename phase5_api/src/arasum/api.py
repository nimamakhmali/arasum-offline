"""Local REST API (FastAPI). Swagger UI: /docs, OpenAPI schema: /openapi.json."""
import hmac
import logging
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import APIRouter, Depends, FastAPI, Header, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from . import __version__
from .config import Settings
from .errors import SummarizerError, Unauthorized, error_payload
from .schemas import ErrorResponse, SummarizeRequest, SummarizeResponse
from .summarizer import Summarizer

log = logging.getLogger("arasum")

DESCRIPTION = (
    "Offline Arabic summarization (fine-tuned AraBART, CTranslate2 INT8, CPU). "
    "No network access is used at runtime. Texts of 300-3000 words are summarised to 10-30% of their "
    "length. Errors share one format: `{\"error\": {\"code\", \"message\", \"details\"}}`."
)


def _auth_dep(settings):
    def check(x_api_key: Optional[str] = Header(default=None)):
        if settings.api_key and not hmac.compare_digest((x_api_key or "").encode(), settings.api_key.encode()):
            raise Unauthorized("Missing or invalid X-API-Key header.")
    return check


class BodyLimitMiddleware:
    """Reject requests whose Content-Length exceeds max_bytes with HTTP 413.

    Pure ASGI on purpose: a BaseHTTPMiddleware raises "No response returned"
    and logs a traceback when the client disconnects before a response exists.
    """

    def __init__(self, app, max_bytes):
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http":
            for name, value in scope.get("headers", ()):
                if name == b"content-length":
                    if value.isdigit() and int(value) > self.max_bytes:
                        response = JSONResponse(status_code=413, content=error_payload(
                            "PAYLOAD_TOO_LARGE", "Request body is too large.", {"max_bytes": self.max_bytes}))
                        await response(scope, receive, send)
                        return
                    break
        await self.app(scope, receive, send)


def create_app(summarizer=None, settings=None, preload=True):
    settings = settings or (summarizer.settings if summarizer else Settings.from_env())
    summ = summarizer or Summarizer(settings)

    @asynccontextmanager
    async def lifespan(app):
        if preload and not summ.loaded:
            try:
                summ.load()
            except SummarizerError as e:
                log.error("model could not be loaded: %s", e.message)
        yield

    app = FastAPI(title="Arabic Offline Summarizer API", version=__version__,
                  description=DESCRIPTION, lifespan=lifespan)
    app.state.summarizer = summ

    app.add_middleware(BodyLimitMiddleware, max_bytes=settings.max_body_bytes)

    @app.exception_handler(SummarizerError)
    async def _summarizer_error(request: Request, exc: SummarizerError):
        headers = {"Retry-After": "5"} if exc.http_status == 503 else None
        return JSONResponse(status_code=exc.http_status, content=exc.to_payload(), headers=headers)

    @app.exception_handler(RequestValidationError)
    async def _validation_error(request: Request, exc: RequestValidationError):
        errs = [{"loc": list(e.get("loc", [])), "msg": e.get("msg"), "type": e.get("type")} for e in exc.errors()]
        return JSONResponse(status_code=422, content=error_payload(
            "INVALID_REQUEST", "Request body is invalid.", {"errors": errs}))

    @app.exception_handler(Exception)
    async def _unexpected(request: Request, exc: Exception):
        log.exception("unhandled error")
        return JSONResponse(status_code=500, content=error_payload("INTERNAL_ERROR", "Internal server error."))

    @app.get("/health", tags=["system"], summary="Liveness and model readiness")
    def health():
        if summ.loaded:
            return {"status": "ok", "model_loaded": True, "version": __version__}
        return JSONResponse(status_code=503, content={
            "status": "model_not_loaded", "model_loaded": False, "version": __version__})

    router = APIRouter(prefix="/v1", dependencies=[Depends(_auth_dep(settings))])

    @router.get("/info", tags=["system"], summary="Limits, defaults and model information")
    def info():
        return {
            "name": "arasum", "version": __version__,
            "model_loaded": summ.loaded,
            "model": summ.engine.info() if summ.loaded and hasattr(summ.engine, "info") else None,
            "limits": {"min_words": settings.min_words, "max_words": settings.max_words,
                       "min_ratio": settings.min_ratio, "max_ratio": settings.max_ratio},
            "defaults": {"ratio": settings.default_ratio, "mbr": False, "format": "paragraph"},
            "auth_required": bool(settings.api_key),
        }

    @router.post("/summarize", tags=["summarization"], summary="Summarise an Arabic text",
                 response_model=SummarizeResponse, response_model_exclude_none=True,
                 responses={401: {"model": ErrorResponse}, 413: {"model": ErrorResponse},
                            422: {"model": ErrorResponse}, 503: {"model": ErrorResponse}})
    def summarize(req: SummarizeRequest):
        r = summ.summarize(req.text, ratio=req.ratio, mbr=req.mbr, fmt=req.format, details=req.details)
        return SummarizeResponse(**r.to_dict())

    app.include_router(router)
    return app


def app_factory():
    """For: uvicorn --factory arasum.api:app_factory"""
    return create_app()
