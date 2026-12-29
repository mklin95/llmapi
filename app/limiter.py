"""Limit how many requests generate and wait at the same time.

State lives in process memory, so the API must run with a single worker.
"""

import asyncio
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from app.errors import APIError

RETRY_AFTER_S = 10


class Limiter:
    def __init__(
        self, *, max_concurrency: int, max_queue: int, queue_timeout_s: float
    ) -> None:
        self._slots = asyncio.Semaphore(max_concurrency)
        self._max_queue = max_queue
        self._queue_timeout_s = queue_timeout_s
        self._waiting = 0

    @asynccontextmanager
    async def slot(self) -> AsyncGenerator[None]:
        """Hold one generation slot. Waiting requests are served in order."""
        await self._acquire()
        try:
            yield
        finally:
            self._slots.release()

    async def _acquire(self) -> None:
        if not self._slots.locked():
            await self._slots.acquire()
            return
        if self._waiting >= self._max_queue:
            raise APIError(
                429,
                "queue_full",
                "The service is busy. Please try again later.",
                headers={"Retry-After": str(RETRY_AFTER_S)},
            )
        self._waiting += 1
        try:
            async with asyncio.timeout(self._queue_timeout_s):
                await self._slots.acquire()
        except TimeoutError as exc:
            raise APIError(
                503, "queue_timeout", "The request waited too long in the queue."
            ) from exc
        finally:
            self._waiting -= 1
