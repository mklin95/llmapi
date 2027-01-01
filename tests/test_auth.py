import subprocess
import sys

import pytest
from pydantic import ValidationError

from app.auth import hash_key
from app.config import Settings
from tests.conftest import API_KEY

CHAT_URL = "/v1/chat/completions"


@pytest.mark.parametrize(
    "header",
    ["", "Bearer", "Bearer wrong-key", "Basic sk-test-key", "sk-test-key"],
)
@pytest.mark.parametrize(("method", "url"), [("GET", "/v1/models"), ("POST", CHAT_URL)])
def test_rejects_missing_or_wrong_key(client, method, url, header):
    # The body is also invalid: authentication must be checked first.
    response = client.request(method, url, headers={"Authorization": header}, json={})

    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"
    error = response.json()["error"]
    assert (error["type"], error["code"]) == ("authentication_error", "invalid_api_key")


def test_hash_is_not_accepted_as_key(client):
    headers = {"Authorization": f"Bearer {hash_key('sk-test-key')}"}

    assert client.get("/v1/models", headers=headers).status_code == 401


@pytest.mark.parametrize(
    ("api_key", "bearer", "status"),
    [
        (API_KEY, None, 200),
        (API_KEY, "wrong-key", 200),
        ("wrong-key", None, 401),
        ("wrong-key", API_KEY, 401),
        ("", API_KEY, 200),  # An empty header counts as not sent.
        (hash_key(API_KEY), None, 401),
        (f"Bearer {API_KEY}", None, 401),
    ],
)
def test_azure_style_header(client, caplog, api_key, bearer, status):
    del client.headers["Authorization"]
    headers = {"api-key": api_key}
    if bearer:
        headers["Authorization"] = f"Bearer {bearer}"

    assert client.get("/v1/models", headers=headers).status_code == status
    assert API_KEY not in caplog.text


def test_health_checks_need_no_key(client, ollama):
    ollama.get("/api/tags").respond(json={"models": [{"name": "test-model:1b"}]})
    del client.headers["Authorization"]

    assert client.get("/healthz").status_code == 200
    assert client.get("/readyz").status_code == 200


def test_lists_public_model_names(client):
    response = client.get("/v1/models")

    assert response.json() == {
        "object": "list",
        "data": [
            {
                "id": "chat-default",
                "object": "model",
                "created": 0,
                "owned_by": "llmapi",
            }
        ],
    }


@pytest.mark.parametrize("value", ["", "sk-raw-key", f"{'a' * 64},", "a" * 63])
def test_refuses_to_start_without_valid_hashes(value):
    with pytest.raises(ValidationError) as error:
        Settings(api_key_hashes=value)
    assert "sk-raw-key" not in str(error.value)


def test_refuses_to_start_when_hashes_are_unset(monkeypatch):
    monkeypatch.delenv("API_KEY_HASHES", raising=False)
    with pytest.raises(ValidationError):
        Settings()


def test_reads_hashes_from_environment(monkeypatch):
    monkeypatch.setenv("API_KEY_HASHES", f"{'A' * 64}, {'b' * 64}")

    assert Settings().api_key_hashes == ("a" * 64, "b" * 64)


def test_key_generator_prints_matching_hash():
    command = [sys.executable, "-m", "app.auth"]
    output = subprocess.run(command, capture_output=True, text=True, check=True).stdout
    key, digest = (line.split()[-1] for line in output.splitlines())

    assert len(key) > 40
    assert hash_key(key) == digest
