from collections.abc import Iterator

import pytest
import respx
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app

OLLAMA_URL = "http://ollama.test"


@pytest.fixture
def ollama() -> Iterator[respx.MockRouter]:
    """Fake Ollama server. Any request without a mocked route fails the test."""
    with respx.mock(base_url=OLLAMA_URL, assert_all_called=False) as router:
        yield router


@pytest.fixture
def client(ollama: respx.MockRouter) -> Iterator[TestClient]:
    settings = Settings(
        model_chat_default="test-model:1b",
        ollama_base_url=OLLAMA_URL,
        num_ctx=8192,
        max_input_chars=6000,
        enable_thinking=False,
    )
    with TestClient(create_app(settings), raise_server_exceptions=False) as client:
        yield client
