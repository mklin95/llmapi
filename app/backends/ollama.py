"""Ollama implementation of the chat backend."""

import json
from collections.abc import AsyncGenerator, Iterator
from contextlib import contextmanager
from typing import Any

import httpx

from app.backends.base import (
    BackendError,
    BackendUnavailableError,
    ChatChunk,
    ChatOptions,
    ChatUsage,
    PromptTooLongError,
)


@contextmanager
def _translate_errors(path: str) -> Iterator[None]:
    """Convert connection and response format errors to backend errors."""
    try:
        yield
    except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
        raise BackendUnavailableError(f"Cannot connect to Ollama: {exc}") from exc
    except httpx.HTTPError as exc:
        raise BackendError(f"{type(exc).__name__} while calling {path}") from exc
    except (ValueError, KeyError, TypeError) as exc:
        raise BackendError(f"Unexpected response format from {path}") from exc


def _check_status(response: httpx.Response, path: str) -> None:
    if response.is_error:
        raise BackendError(f"HTTP {response.status_code} from {path}")


def _final_chunk(data: dict[str, Any]) -> ChatChunk:
    completion_tokens = data.get("eval_count", 0)
    generation_ns = data.get("eval_duration", 0)
    speed = completion_tokens / (generation_ns / 1e9) if generation_ns else 0
    return ChatChunk(
        finish_reason="length" if data["done_reason"] == "length" else "stop",
        usage=ChatUsage(
            prompt_tokens=data.get("prompt_eval_count", 0),
            completion_tokens=completion_tokens,
            tokens_per_s=round(speed, 1),
        ),
    )


class OllamaBackend:
    def __init__(
        self, client: httpx.AsyncClient, *, num_ctx: int, enable_thinking: bool
    ) -> None:
        self._client = client
        self._num_ctx = num_ctx
        self._enable_thinking = enable_thinking

    async def stream_chat(
        self, model: str, messages: list[dict[str, str]], options: ChatOptions
    ) -> AsyncGenerator[ChatChunk]:
        path = "/api/chat"
        payload = self._payload(model, messages, options)
        finished = False
        with _translate_errors(path):
            async with self._client.stream("POST", path, json=payload) as response:
                if response.status_code == 400:
                    await response.aread()
                    if "context length" in response.text:
                        raise PromptTooLongError(f"Prompt too long for {path}")
                _check_status(response, path)
                # Ollama sends NDJSON: one JSON object per line.
                async for line in response.aiter_lines():
                    data = json.loads(line)
                    if "error" in data:
                        raise BackendError(f"Error in the stream from {path}")
                    if content := data["message"]["content"]:
                        yield ChatChunk(content=content)
                    if data["done"]:
                        finished = True
                        yield _final_chunk(data)
        if not finished:
            raise BackendError(f"Incomplete stream from {path}")

    async def has_model(self, model: str) -> bool:
        path = "/api/tags"
        with _translate_errors(path):
            response = await self._client.get(path, timeout=5)
            _check_status(response, path)
            return any(item["name"] == model for item in response.json()["models"])

    def _payload(
        self,
        model: str,
        messages: list[dict[str, str]],
        options: ChatOptions,
    ) -> dict[str, Any]:
        return {
            "model": model,
            "messages": messages,
            "stream": True,
            "think": self._enable_thinking,
            "options": {
                "num_ctx": self._num_ctx,
                "num_predict": options.max_tokens,
                "temperature": options.temperature,
                "top_p": options.top_p,
            },
        }
