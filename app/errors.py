"""Single error format for every failed request."""

import traceback
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException

from app.backends.base import (
    BackendError,
    BackendUnavailableError,
    GenerationTimeoutError,
    PromptTooLongError,
)

APP_DIR = str(Path(__file__).parent)


class APIError(Exception):
    def __init__(
        self,
        status: int,
        code: str,
        message: str,
        *,
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message
        self.headers = headers


def error_body(
    record: dict[str, Any], status: int, code: str, message: str
) -> dict[str, Any]:
    """Build the error body and add the error code to the request's log record."""
    record["error"] = code
    error_type = {401: "authentication_error", 429: "rate_limit_error"}.get(
        status, "api_error" if status >= 500 else "invalid_request_error"
    )
    error = {
        "type": error_type,
        "code": code,
        "message": message,
        "request_id": record["request_id"],
    }
    return {"error": error}


def failure_body(record: dict[str, Any], exc: Exception) -> tuple[int, dict[str, Any]]:
    """Describe a failed generation. Details are logged, never sent to the client."""
    match exc:
        case PromptTooLongError():
            status, code = 413, "input_too_long"
            message = "The input has too many tokens for the model."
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
    if isinstance(exc, BackendError):
        record["detail"] = str(exc)
    else:
        # The message of an unexpected exception may contain user input, so log
        # only its type and location.
        record["detail"] = type(exc).__name__
        frames = traceback.extract_tb(exc.__traceback__)
        own_frames = [f for f in frames if f.filename.startswith(APP_DIR)]
        record["traceback"] = [
            f"{f.filename}:{f.lineno} {f.name}" for f in [*own_frames[-5:], frames[-1]]
        ]
    return status, error_body(record, status, code, message)


async def handle_api_error(request: Request, exc: APIError) -> JSONResponse:
    body = error_body(request.state.record, exc.status, exc.code, exc.message)
    return JSONResponse(body, status_code=exc.status, headers=exc.headers)


async def handle_validation_error(
    request: Request, exc: RequestValidationError
) -> JSONResponse:
    # Report the location and reason only. The rejected input may be private.
    problems = [
        f"{'.'.join(str(part) for part in error['loc'][1:]) or 'body'}: {error['msg']}"
        for error in exc.errors()
    ]
    body = error_body(request.state.record, 422, "invalid_request", "; ".join(problems))
    return JSONResponse(body, status_code=422)


async def handle_http_exception(request: Request, exc: HTTPException) -> JSONResponse:
    code = {404: "not_found", 405: "method_not_allowed"}.get(
        exc.status_code, "http_error"
    )
    body = error_body(request.state.record, exc.status_code, code, str(exc.detail))
    return JSONResponse(body, status_code=exc.status_code, headers=exc.headers)


async def handle_backend_error(request: Request, exc: BackendError) -> JSONResponse:
    status, body = failure_body(request.state.record, exc)
    return JSONResponse(body, status_code=status)


def register_error_handlers(app: FastAPI) -> None:
    # Unexpected exceptions are handled in app.request_log.
    app.add_exception_handler(APIError, handle_api_error)
    app.add_exception_handler(RequestValidationError, handle_validation_error)
    app.add_exception_handler(HTTPException, handle_http_exception)
    app.add_exception_handler(BackendError, handle_backend_error)
