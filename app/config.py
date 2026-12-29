"""Settings read from environment variables."""

import re
from typing import Annotated

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict


class Settings(BaseSettings):
    # Never print rejected values: someone may paste a raw key by mistake.
    model_config = SettingsConfigDict(hide_input_in_errors=True)

    # Required, so the API refuses to start without authentication.
    api_key_hashes: Annotated[tuple[str, ...], NoDecode]

    model_chat_default: str = "gemma4:e4b-it-qat"
    ollama_base_url: str = "http://ollama:11434"
    num_ctx: int = 8192
    max_input_chars: int = 6000
    max_concurrency: int = Field(default=1, ge=1)
    max_queue: int = Field(default=3, ge=0)
    queue_timeout_s: float = 60
    generation_timeout_s: float = 120
    enable_thinking: bool = False

    @field_validator("api_key_hashes", mode="before")
    @classmethod
    def parse_hashes(cls, value: str) -> tuple[str, ...]:
        hashes = tuple(part.strip().lower() for part in value.split(","))
        if not all(re.fullmatch(r"[0-9a-f]{64}", item) for item in hashes):
            raise ValueError(
                "must be a comma-separated list of SHA-256 hashes; "
                "create one with: python -m app.auth"
            )
        return hashes

    @property
    def models(self) -> dict[str, str]:
        """Map public model aliases to backend model names."""
        return {"chat-default": self.model_chat_default}
