from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI

from app.backends.ollama import OllamaBackend
from app.config import Settings
from app.errors import register_error_handlers
from app.routers import chat, health


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        # The read timeout must cover model loading, which can take 20 seconds.
        timeout = httpx.Timeout(settings.generation_timeout_s, connect=5)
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
    register_error_handlers(app)
    app.include_router(chat.router)
    app.include_router(health.router)
    return app


app = create_app()
