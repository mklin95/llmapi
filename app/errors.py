"""Single error format for every failed request."""

import logging
import uuid
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException

from app.backends.base import (
    BackendError,
    BackendUnavailableError,
    GenerationTimeoutError,
)

logger = logging.getLogger("uvicorn.error")


class APIError(Exception):
    def __init__(self, status: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message


def error_response(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse(_format(status, code, message), status_code=status)


def error_body(exc: Exception) -> tuple[int, dict[str, Any]]:
    """Describe a failure while serving a request, and log its details.

    The details are never sent to the client.
    """
    match exc:
        case GenerationTimeoutError():
            status, code = 504, "generation_timeout"
            message = "The model did not finish in time."
        case BackendUnavailableError():
            status, code = 503, "backend_unavailable"
            message = "The model backend is unavailable."
        case BackendError():
            status, code = 502, "backend_error"
            message = "The model backend returned an error."
        case _:
            status, code, message = 500, "internal_error", "Internal server error."
    body = _format(status, code, message)
    detail = str(exc) if isinstance(exc, BackendError) else type(exc).__name__
    logger.error("%s %s: %s", body["error"]["request_id"], code, detail)
    return status, body


def _format(status: int, code: str, message: str) -> dict[str, Any]:
    error = {
        "type": "api_error" if status >= 500 else "invalid_request_error",
        "code": code,
        "message": message,
        "request_id": f"req_{uuid.uuid4().hex}",
    }
    return {"error": error}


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


async def handle_failure(_: Request, exc: Exception) -> JSONResponse:
    status, body = error_body(exc)
    return JSONResponse(body, status_code=status)


def register_error_handlers(app: FastAPI) -> None:
    app.add_exception_handler(APIError, handle_api_error)
    app.add_exception_handler(RequestValidationError, handle_validation_error)
    app.add_exception_handler(HTTPException, handle_http_exception)
    app.add_exception_handler(BackendError, handle_failure)
    app.add_exception_handler(Exception, handle_failure)
