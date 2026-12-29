"""Turn backend chunks into a Server-Sent Events (SSE) response."""

import asyncio
import json
from collections.abc import AsyncGenerator
from contextlib import aclosing
from typing import Any

from fastapi.responses import StreamingResponse
from starlette.types import Receive, Scope, Send

from app.backends.base import ChatChunk
from app.errors import failure_body
from app.schemas import ChatCompletionChunk, ChunkChoice


async def to_sse(
    first: ChatChunk,
    rest: AsyncGenerator[ChatChunk],
    *,
    completion_id: str,
    created: int,
    model: str,
    record: dict[str, Any],
) -> AsyncGenerator[str]:
    """Format each chunk as an SSE event and finish with [DONE]."""

    def event(chunk: ChatChunk) -> str:
        data = ChatCompletionChunk(
            id=completion_id,
            created=created,
            model=model,
            choices=[
                ChunkChoice(
                    delta={"content": chunk.content} if chunk.content else {},
                    finish_reason=chunk.finish_reason,
                )
            ],
        )
        return f"data: {data.model_dump_json()}\n\n"

    try:
        yield event(first)
        async for chunk in rest:
            yield event(chunk)
    except Exception as exc:
        # The 200 status has already been sent, so report the error as an event.
        _, body = failure_body(record, exc)
        yield f"data: {json.dumps(body)}\n\n"
    else:
        yield "data: [DONE]\n\n"


class EventStreamResponse(StreamingResponse):
    """SSE response that always closes its source, even if the client disconnects.

    Starlette does not close a generator that is paused at a yield. Without the
    explicit close, the source would keep its slot and Ollama its GPU time.
    """

    media_type = "text/event-stream"

    def __init__(
        self,
        events: AsyncGenerator[str],
        source: AsyncGenerator[ChatChunk],
        *,
        send_timeout_s: float,
    ) -> None:
        super().__init__(events, headers={"Cache-Control": "no-cache"})
        self._events = events
        self._source = source
        self._send_timeout_s = send_timeout_s

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        async with aclosing(self._source), aclosing(self._events):
            try:
                # A client that stops reading must not hold a slot forever.
                async with asyncio.timeout(self._send_timeout_s):
                    await super().__call__(scope, receive, send)
            except TimeoutError:
                scope["state"]["record"]["error"] = "client_stalled"
