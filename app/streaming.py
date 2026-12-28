"""Turn backend chunks into a Server-Sent Events (SSE) response."""

import asyncio
import json
from collections.abc import AsyncGenerator
from contextlib import aclosing

from fastapi.responses import StreamingResponse
from starlette.types import Receive, Scope, Send

from app.backends.base import ChatChunk, GenerationTimeoutError
from app.errors import error_body
from app.schemas import ChatCompletionChunk, ChunkChoice


async def with_deadline(
    chunks: AsyncGenerator[ChatChunk], deadline: float
) -> AsyncGenerator[ChatChunk]:
    """Limit the total generation time. The deadline uses the event loop clock."""
    async with aclosing(chunks):
        while True:
            try:
                async with asyncio.timeout_at(deadline):
                    chunk = await anext(chunks)
            except StopAsyncIteration:
                return
            except TimeoutError as exc:
                raise GenerationTimeoutError("Streaming generation timed out") from exc
            yield chunk


async def to_sse(
    first: ChatChunk,
    rest: AsyncGenerator[ChatChunk],
    *,
    completion_id: str,
    created: int,
    model: str,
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
        _, body = error_body(exc)
        yield f"data: {json.dumps(body)}\n\n"
    else:
        yield "data: [DONE]\n\n"


class EventStreamResponse(StreamingResponse):
    """SSE response that always closes its source, even if the client disconnects.

    Starlette does not close a generator that is paused at a yield. Without the
    explicit close, Ollama could keep generating for a client that has left.
    """

    media_type = "text/event-stream"

    def __init__(
        self, events: AsyncGenerator[str], source: AsyncGenerator[ChatChunk]
    ) -> None:
        super().__init__(events, headers={"Cache-Control": "no-cache"})
        self._events = events
        self._source = source

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        async with aclosing(self._source), aclosing(self._events):
            await super().__call__(scope, receive, send)
