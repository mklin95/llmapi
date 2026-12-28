"""Ollama implementation of the chat backend."""

from typing import Any

import httpx

from app.backends.base import BackendError, BackendUnavailableError, ChatResult


class OllamaBackend:
    def __init__(
        self, client: httpx.AsyncClient, *, num_ctx: int, enable_thinking: bool
    ) -> None:
        self._client = client
        self._num_ctx = num_ctx
        self._enable_thinking = enable_thinking

    async def chat(
        self,
        model: str,
        messages: list[dict[str, str]],
        *,
        max_tokens: int,
        temperature: float,
        top_p: float,
    ) -> ChatResult:
        payload = {
            "model": model,
            "messages": messages,
            "stream": False,
            "think": self._enable_thinking,
            "options": {
                "num_ctx": self._num_ctx,
                "num_predict": max_tokens,
                "temperature": temperature,
                "top_p": top_p,
            },
        }
        data = await self._request("POST", "/api/chat", json=payload)
        try:
            return ChatResult(
                content=data["message"]["content"],
                finish_reason="length" if data["done_reason"] == "length" else "stop",
                prompt_tokens=data["prompt_eval_count"],
                completion_tokens=data["eval_count"],
            )
        except (KeyError, TypeError) as exc:
            raise BackendError("Unexpected chat response format") from exc

    async def has_model(self, model: str) -> bool:
        data = await self._request("GET", "/api/tags", timeout=5)
        try:
            return any(item["name"] == model for item in data["models"])
        except (KeyError, TypeError) as exc:
            raise BackendError("Unexpected model list format") from exc

    async def _request(self, method: str, path: str, **kwargs: Any) -> Any:
        try:
            response = await self._client.request(method, path, **kwargs)
        except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
            raise BackendUnavailableError(f"Cannot connect to Ollama: {exc}") from exc
        except httpx.HTTPError as exc:
            raise BackendError(f"{type(exc).__name__} while calling {path}") from exc
        if response.is_error:
            raise BackendError(f"HTTP {response.status_code} from {path}")
        try:
            return response.json()
        except ValueError as exc:
            raise BackendError(f"Invalid JSON from {path}") from exc
