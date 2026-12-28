"""Interface between the API and an inference engine."""

from dataclasses import dataclass
from typing import Literal, Protocol


class BackendError(Exception):
    """The backend answered with an error or an unusable response."""


class BackendUnavailableError(BackendError):
    """The backend cannot be reached."""


@dataclass(frozen=True)
class ChatResult:
    content: str
    finish_reason: Literal["stop", "length"]
    prompt_tokens: int
    completion_tokens: int


class ChatBackend(Protocol):
    async def chat(
        self,
        model: str,
        messages: list[dict[str, str]],
        *,
        max_tokens: int,
        temperature: float,
        top_p: float,
    ) -> ChatResult: ...

    async def has_model(self, model: str) -> bool: ...
