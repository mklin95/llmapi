import httpx
import pytest


def test_healthz_does_not_need_ollama(client):
    response = client.get("/healthz")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_readyz_when_model_is_downloaded(client, ollama):
    ollama.get("/api/tags").respond(json={"models": [{"name": "test-model:1b"}]})

    assert client.get("/readyz").status_code == 200


def test_readyz_when_model_is_missing(client, ollama):
    ollama.get("/api/tags").respond(json={"models": [{"name": "other:1b"}]})

    response = client.get("/readyz")

    assert response.status_code == 503
    assert response.json()["error"]["code"] == "backend_unavailable"


@pytest.mark.parametrize(
    "failure",
    [
        {"side_effect": httpx.ConnectError},
        {"side_effect": httpx.ReadTimeout},
        {"return_value": httpx.Response(500)},
    ],
    ids=["down", "timeout", "http-500"],
)
def test_readyz_when_ollama_fails(client, ollama, failure):
    ollama.get("/api/tags").mock(**failure)

    response = client.get("/readyz")

    assert response.status_code == 503
    assert response.json()["error"]["code"] == "backend_unavailable"
