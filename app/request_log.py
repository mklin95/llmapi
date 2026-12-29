"""Write one JSON log line per request, without keys or message content."""

import json
import logging
import time
import uuid
from datetime import UTC, datetime
from typing import Any

from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.errors import failure_body

logger = logging.getLogger("app.request")


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        data: dict[str, Any] = {
            "time": datetime.fromtimestamp(record.created, UTC).isoformat(
                timespec="milliseconds"
            ),
            "level": record.levelname,
            "message": record.getMessage(),
            **getattr(record, "fields", {}),
        }
        if record.exc_info:
            data["exception"] = self.formatException(record.exc_info)
        return json.dumps(data, ensure_ascii=False)


class RequestLogMiddleware:
    """Create a record that handlers fill in, then log it when the request ends."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        record: dict[str, Any] = {
            "request_id": f"req_{uuid.uuid4().hex}",
            "method": scope["method"],
            "path": scope["path"],
            "status": None,
        }
        scope.setdefault("state", {})["record"] = record
        start = time.perf_counter()

        async def send_and_record(message: Message) -> None:
            if message["type"] == "http.response.start":
                record["status"] = message["status"]
            await send(message)

        try:
            await self.app(scope, receive, send_and_record)
        except Exception as exc:
            status, body = failure_body(record, exc)
            if record["status"] is None:
                response = JSONResponse(body, status_code=status)
                await response(scope, receive, send_and_record)
        finally:
            record["duration_s"] = round(time.perf_counter() - start, 3)
            logger.log(_level(record), "request", extra={"fields": record})


def _level(record: dict[str, Any]) -> int:
    status = record["status"] or 500
    if status >= 500 or (status == 200 and "error" in record):
        return logging.ERROR
    if record["path"] in ("/healthz", "/readyz"):
        return logging.DEBUG  # Probes run every few seconds.
    return logging.INFO
