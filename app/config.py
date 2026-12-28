"""Settings read from environment variables."""

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    model_chat_default: str = "gemma4:e4b-it-qat"
    ollama_base_url: str = "http://ollama:11434"
    num_ctx: int = 8192
    max_input_chars: int = 6000
    generation_timeout_s: float = 120
    enable_thinking: bool = False

    @property
    def models(self) -> dict[str, str]:
        """Map public model aliases to backend model names."""
        return {"chat-default": self.model_chat_default}
