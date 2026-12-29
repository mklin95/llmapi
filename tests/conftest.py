from collections.abc import Iterator

import pytest
import respx
from fastapi.testclient import TestClient

from app.auth import hash_key
from app.config import Settings
from app.main import create_app

OLLAMA_URL = "http://ollama.test"
API_KEY = "sk-test-key"


@pytest.fixture
def ollama() -> Iterator[respx.MockRouter]:
    """Fake Ollama server. Any request without a mocked route fails the test."""
    with respx.mock(base_url=OLLAMA_URL, assert_all_called=False) as router:
        yield router


@pytest.fixture
def client(ollama: respx.MockRouter) -> Iterator[TestClient]:
    settings = Settings(
        api_key_hashes=f"{'0' * 64},{hash_key(API_KEY)}",
        model_chat_default="test-model:1b",
        ollama_base_url=OLLAMA_URL,
        num_ctx=8192,
        max_input_chars=6000,
        enable_thinking=False,
    )
    headers = {"Authorization": f"Bearer {API_KEY}"}
    with TestClient(create_app(settings), headers=headers) as client:
        yield client
