"""Queue a request, run it on the backend, and record its metrics."""

import asyncio
import time
from collections.abc import AsyncGenerator, Coroutine
from contextlib import aclosing
from typing import Any

from fastapi import Request

from app.backends.base import ChatChunk, GenerationTimeoutError
from app.errors import APIError
from app.limiter import Limiter


async def generate(
    chunks: AsyncGenerator[ChatChunk],
    *,
    limiter: Limiter,
    timeout_s: float,
    record: dict[str, Any],
) -> AsyncGenerator[ChatChunk]:
    """Wait for a slot, then yield the reply.

    The slot is held until this generator ends or is closed, so a streamed reply
    keeps it until the last chunk. Callers must always close the generator.
    """
    start = time.perf_counter()
    try:
        # The backend is not contacted until the first chunk is requested.
        async with limiter.slot(), aclosing(with_deadline(chunks, timeout_s)) as reply:
            started = time.perf_counter()
            record["queue_s"] = round(started - start, 3)
            async for chunk in reply:
                if chunk.content and "first_token_s" not in record:
                    record["first_token_s"] = round(time.perf_counter() - started, 3)
                if chunk.usage:
                    record["finish_reason"] = chunk.finish_reason
                    record["prompt_tokens"] = chunk.usage.prompt_tokens
                    record["completion_tokens"] = chunk.usage.completion_tokens
                    record["tokens_per_s"] = chunk.usage.tokens_per_s
                yield chunk
    except (asyncio.CancelledError, GeneratorExit):
        record["cancelled"] = True
        raise


async def with_deadline(
    chunks: AsyncGenerator[ChatChunk], timeout_s: float
) -> AsyncGenerator[ChatChunk]:
    """Limit the total generation time, including model loading."""
    deadline = asyncio.get_running_loop().time() + timeout_s
    async with aclosing(chunks):
        while True:
            try:
                async with asyncio.timeout_at(deadline):
                    chunk = await anext(chunks)
            except StopAsyncIteration:
                return
            except TimeoutError as exc:
                raise GenerationTimeoutError("Generation timed out") from exc
            yield chunk


async def cancel_on_disconnect[T](request: Request, work: Coroutine[Any, Any, T]) -> T:
    """Run work, but cancel it if the client leaves first.

    The request body must already have been read.
    """

    async def wait_for_disconnect() -> None:
        while (await request.receive())["type"] != "http.disconnect":
            pass

    task = asyncio.create_task(work)
    watcher = asyncio.create_task(wait_for_disconnect())
    try:
        await asyncio.wait({task, watcher}, return_when=asyncio.FIRST_COMPLETED)
        if task.done():
            return task.result()
        raise APIError(499, "client_disconnected", "The client closed the connection.")
    finally:
        task.cancel()
        watcher.cancel()
        # Wait for the cleanup, which releases the slot and stops the backend.
        await asyncio.gather(task, watcher, return_exceptions=True)
