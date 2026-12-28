"""Single error format for every failed request."""

import logging
import uuid

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException

from app.backends.base import BackendError, BackendUnavailableError

logger = logging.getLogger("uvicorn.error")


class APIError(Exception):
    def __init__(self, status: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message


def error_response(
    status: int, code: str, message: str, *, detail: str | None = None
) -> JSONResponse:
    """Build an error response. The detail is logged but never sent to the client."""
    request_id = f"req_{uuid.uuid4().hex}"
    if detail is not None:
        logger.error("%s %s: %s", request_id, code, detail)
    error = {
        "type": "api_error" if status >= 500 else "invalid_request_error",
        "code": code,
        "message": message,
        "request_id": request_id,
    }
    return JSONResponse({"error": error}, status_code=status)


async def handle_api_error(_: Request, exc: APIError) -> JSONResponse:
    return error_response(exc.status, exc.code, exc.message)


async def handle_validation_error(
    _: Request, exc: RequestValidationError
) -> JSONResponse:
    # Report the location and reason only. The rejected input may be private.
    problems = [
        f"{'.'.join(str(part) for part in error['loc'][1:]) or 'body'}: {error['msg']}"
        for error in exc.errors()
    ]
    return error_response(422, "invalid_request", "; ".join(problems))


async def handle_http_exception(_: Request, exc: HTTPException) -> JSONResponse:
    code = {404: "not_found", 405: "method_not_allowed"}.get(
        exc.status_code, "http_error"
    )
    response = error_response(exc.status_code, code, str(exc.detail))
    response.headers.update(exc.headers or {})
    return response


async def handle_backend_unavailable(
    _: Request, exc: BackendUnavailableError
) -> JSONResponse:
    return error_response(
        503,
        "backend_unavailable",
        "The model backend is unavailable.",
        detail=str(exc),
    )


async def handle_backend_error(_: Request, exc: BackendError) -> JSONResponse:
    return error_response(
        502, "backend_error", "The model backend returned an error.", detail=str(exc)
    )


async def handle_unexpected_error(_: Request, exc: Exception) -> JSONResponse:
    return error_response(
        500, "internal_error", "Internal server error.", detail=type(exc).__name__
    )


def register_error_handlers(app: FastAPI) -> None:
    app.add_exception_handler(APIError, handle_api_error)
    app.add_exception_handler(RequestValidationError, handle_validation_error)
    app.add_exception_handler(HTTPException, handle_http_exception)
    app.add_exception_handler(BackendUnavailableError, handle_backend_unavailable)
    app.add_exception_handler(BackendError, handle_backend_error)
    app.add_exception_handler(Exception, handle_unexpected_error)
