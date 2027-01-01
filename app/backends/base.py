"""Interface between the API and an inference engine."""

from collections.abc import AsyncGenerator
from dataclasses import dataclass
from typing import Literal, Protocol

FinishReason = Literal["stop", "length"]


class BackendError(Exception):
    """The backend answered with an error or an unusable response."""


class BackendUnavailableError(BackendError):
    """The backend cannot be reached."""


class PromptTooLongError(BackendError):
    """The input has more tokens than the context can hold."""


class GenerationTimeoutError(BackendError):
    """The backend did not finish within the time limit."""


@dataclass(frozen=True)
class ChatOptions:
    max_tokens: int
    temperature: float
    top_p: float


@dataclass(frozen=True)
class ChatUsage:
    prompt_tokens: int
    completion_tokens: int
    tokens_per_s: float


@dataclass(frozen=True)
class ChatChunk:
    """One piece of a reply. Only the last one has a finish reason and usage."""

    content: str = ""
    finish_reason: FinishReason | None = None
    usage: ChatUsage | None = None


class ChatBackend(Protocol):
    def stream_chat(
        self, model: str, messages: list[dict[str, str]], options: ChatOptions
    ) -> AsyncGenerator[ChatChunk]:
        """Yield the reply in pieces. Closing the generator stops generation."""
        ...

    async def has_model(self, model: str) -> bool: ...
