import httpx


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


def test_readyz_when_ollama_is_down(client, ollama):
    ollama.get("/api/tags").mock(side_effect=httpx.ConnectError)

    response = client.get("/readyz")

    assert response.status_code == 503
    assert response.json()["error"]["code"] == "backend_unavailable"
