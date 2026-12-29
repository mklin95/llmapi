from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI

from app.backends.ollama import OllamaBackend
from app.config import Settings
from app.errors import register_error_handlers
from app.limiter import Limiter
from app.metrics import Metrics
from app.request_log import RequestLogMiddleware
from app.routers import chat, health, metrics, models


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        # The chat router limits the total time, so only connecting is limited here.
        timeout = httpx.Timeout(None, connect=5)
        async with httpx.AsyncClient(
            base_url=settings.ollama_base_url, timeout=timeout
        ) as client:
            app.state.backend = OllamaBackend(
                client,
                num_ctx=settings.num_ctx,
                enable_thinking=settings.enable_thinking,
            )
            yield

    app = FastAPI(title="llmapi", version="0.1.0", lifespan=lifespan)
    app.state.settings = settings
    app.state.limiter = Limiter(
        max_concurrency=settings.max_concurrency,
        max_queue=settings.max_queue,
        queue_timeout_s=settings.queue_timeout_s,
    )
    app.state.metrics = Metrics(app.state.limiter)
    app.add_middleware(RequestLogMiddleware, metrics=app.state.metrics)
    register_error_handlers(app)
    app.include_router(chat.router)
    app.include_router(models.router)
    app.include_router(health.router)
    app.include_router(metrics.router)
    return app
