import asyncio
import json

import pytest

from tests.test_limiter import FakeOllama, asgi_client, disconnect_when, wait_until
from tests.test_request_log import ANSWER, QUESTION, REPLY, URL, body


def read(client):
    """Return the metrics as a dict of sample names and values."""
    response = client.get("/metrics")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain")
    lines = [ln for ln in response.text.splitlines() if not ln.startswith("#")]
    return {name: float(value) for name, value in (ln.rsplit(" ", 1) for ln in lines)}


def requests(path, status, error=""):
    labels = f'error="{error}",path="{path}",status="{status}"'
    return f"llmapi_requests_total{{{labels}}}"


@pytest.mark.parametrize("stream", [False, True])
def test_completed_reply(client, ollama, stream):
    text = "".join(json.dumps(line) + "\n" for line in REPLY)
    ollama.post("/api/chat").respond(text=text)

    client.post(URL, json=body(stream=stream))

    metrics = read(client)
    assert metrics[requests(URL, 200)] == 1
    assert metrics['llmapi_tokens_total{type="prompt"}'] == 12
    assert metrics['llmapi_tokens_total{type="completion"}'] == 30
    assert metrics["llmapi_generation_tokens_per_second_sum"] == 60
    for name in ("chat_duration", "queue", "first_token"):
        assert metrics[f"llmapi_{name}_seconds_count"] == 1


def test_no_key_needed_and_no_private_content(client, ollama):
    text = "".join(json.dumps(line) + "\n" for line in REPLY)
    ollama.post("/api/chat").respond(text=text)
    client.post(URL, json=body())
    del client.headers["Authorization"]

    response = client.get("/metrics")

    assert response.status_code == 200
    assert QUESTION not in response.text
    assert ANSWER not in response.text


def test_errors_are_counted_by_code(client, ollama):
    ollama.post("/api/chat").respond(500)
    client.post(URL, json=body())
    client.post(URL, json=body(), headers={"Authorization": "Bearer sk-wrong"})

    metrics = read(client)
    assert metrics[requests(URL, 502, "backend_error")] == 1
    assert metrics[requests(URL, 401, "invalid_api_key")] == 1
    assert metrics["llmapi_chat_duration_seconds_count"] == 0


def test_error_during_stream_is_counted(client, ollama):
    ollama.post("/api/chat").respond(text=json.dumps(REPLY[0]) + "\n")

    client.post(URL, json=body(stream=True))

    assert read(client)[requests(URL, 200, "backend_error")] == 1


def test_unknown_paths_share_one_label(client):
    for number in range(3):
        client.get(f"/unknown/{number}")

    metrics = read(client)
    assert metrics[requests("unmatched", 404, "not_found")] == 3
    assert not any("/unknown/" in name for name in metrics)


def test_active_queued_and_cancelled_requests(client, ollama):
    async def run():
        server = FakeOllama(ollama)
        limiter = client.app.state.limiter
        async with asgi_client(client.app) as http:
            tasks = [asyncio.create_task(http.post(URL, json=body())) for _ in range(3)]
            await wait_until(lambda: server.active == 1 and limiter.waiting == 2)
            text = (await http.get("/metrics")).text
            assert "llmapi_active_generations 1.0" in text
            assert "llmapi_queued_requests 2.0" in text

            server.finish.set()
            await asyncio.gather(*tasks)
            text = (await http.get("/metrics")).text
            assert "llmapi_active_generations 0.0" in text
            assert "llmapi_queued_requests 0.0" in text

        server.finish.clear()
        streaming = body(stream=True)
        await disconnect_when(client.app, streaming, lambda: server.active == 1)

    asyncio.run(run())
    assert read(client)[requests(URL, 200, "cancelled")] == 1
