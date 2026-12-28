"""Interface between the API and an inference engine."""

from collections.abc import AsyncGenerator
from dataclasses import dataclass
from typing import Literal, Protocol

FinishReason = Literal["stop", "length"]


class BackendError(Exception):
    """The backend answered with an error or an unusable response."""


class BackendUnavailableError(BackendError):
    """The backend cannot be reached."""


class GenerationTimeoutError(BackendError):
    """The backend did not finish within the time limit."""


@dataclass(frozen=True)
class ChatOptions:
    max_tokens: int
    temperature: float
    top_p: float


@dataclass(frozen=True)
class ChatResult:
    content: str
    finish_reason: FinishReason
    prompt_tokens: int
    completion_tokens: int


@dataclass(frozen=True)
class ChatChunk:
    """One piece of a streamed reply. Only the last one has a finish reason."""

    content: str = ""
    finish_reason: FinishReason | None = None


class ChatBackend(Protocol):
    async def chat(
        self, model: str, messages: list[dict[str, str]], options: ChatOptions
    ) -> ChatResult: ...

    def stream_chat(
        self, model: str, messages: list[dict[str, str]], options: ChatOptions
    ) -> AsyncGenerator[ChatChunk]:
        """Yield the reply in pieces. Closing the generator stops generation."""
        ...

    async def has_model(self, model: str) -> bool: ...
