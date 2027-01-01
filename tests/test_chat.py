import asyncio
import json

import httpx
import pytest

URL = "/v1/chat/completions"
OLLAMA_REPLY = {
    "model": "test-model:1b",
    "message": {"role": "assistant", "content": "Hello!"},
    "done": True,
    "done_reason": "stop",
    "prompt_eval_count": 12,
    "eval_count": 3,
}


def body(content="Hi", **fields):
    messages = [{"role": "user", "content": content}]
    return {"model": "chat-default", "messages": messages, **fields}


def assert_error(response, status, code):
    assert response.status_code == status
    error = response.json()["error"]
    assert error["code"] == code
    assert error["request_id"].startswith("req_")
    assert set(error) == {"type", "code", "message", "request_id"}


def test_returns_openai_format(client, ollama):
    ollama.post("/api/chat").respond(json=OLLAMA_REPLY)

    response = client.post(URL, json=body())

    assert response.status_code == 200
    data = response.json()
    assert data.pop("id").startswith("chatcmpl-")
    assert isinstance(data.pop("created"), int)
    assert data == {
        "object": "chat.completion",
        "model": "chat-default",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "Hello!"},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 12, "completion_tokens": 3, "total_tokens": 15},
    }


def test_sends_expected_request_to_ollama(client, ollama):
    route = ollama.post("/api/chat").respond(json=OLLAMA_REPLY)

    client.post(URL, json=body(max_tokens=100, temperature=0.2, top_p=0.5))

    assert json.loads(route.calls.last.request.content) == {
        "model": "test-model:1b",
        "messages": [{"role": "user", "content": "Hi"}],
        "stream": True,
        "think": False,
        "options": {
            "num_ctx": 8192,
            "num_predict": 100,
            "temperature": 0.2,
            "top_p": 0.5,
        },
    }


def test_reports_token_limit(client, ollama):
    ollama.post("/api/chat").respond(json={**OLLAMA_REPLY, "done_reason": "length"})

    response = client.post(URL, json=body())

    assert response.json()["choices"][0]["finish_reason"] == "length"


def test_unknown_model(client):
    assert_error(
        client.post(URL, json=body(model="gpt-unknown")), 404, "model_not_found"
    )


def test_input_length_limit(client, ollama):
    ollama.post("/api/chat").respond(json=OLLAMA_REPLY)

    assert client.post(URL, json=body("字" * 6000)).status_code == 200
    assert_error(client.post(URL, json=body("字" * 6001)), 413, "input_too_long")


@pytest.mark.parametrize("stream", [False, True])
def test_input_with_too_many_tokens(client, ollama, stream):
    message = "the prompt is longer than the context length currently available"
    ollama.post("/api/chat").respond(400, json={"error": message})

    response = client.post(URL, json=body(stream=stream))

    assert_error(response, 413, "input_too_long")


def test_invalid_unicode(client):
    # Half of an emoji, for example after a client cut a string in the middle.
    content = json.dumps(body("\ud83d"))
    headers = {"Content-Type": "application/json"}

    response = client.post(URL, content=content, headers=headers)

    assert_error(response, 422, "invalid_request")
    assert "Unicode" in response.json()["error"]["message"]


def test_invalid_request_does_not_echo_input(client):
    response = client.post(URL, json={"messages": "private text"})

    assert_error(response, 422, "invalid_request")
    assert "model" in response.json()["error"]["message"]
    assert "private text" not in response.text


def test_malformed_json(client):
    assert_error(client.post(URL, content="{"), 422, "invalid_request")


@pytest.mark.parametrize(
    "reply",
    [
        httpx.Response(500, json={"error": "secret detail"}),
        httpx.Response(400, json={"error": "bad option"}),
        httpx.Response(404, json={"error": "model not found"}),
        httpx.Response(200, text="not json"),
        httpx.Response(200, json={"done": True}),
        httpx.Response(200, json=[]),
    ],
    ids=[
        "http-500",
        "http-400",
        "http-404",
        "not-json",
        "missing-fields",
        "not-an-object",
    ],
)
def test_backend_error(client, ollama, reply):
    ollama.post("/api/chat").mock(return_value=reply)

    response = client.post(URL, json=body())

    assert_error(response, 502, "backend_error")
    assert "secret detail" not in response.text


def test_dropped_connection(client, ollama):
    ollama.post("/api/chat").mock(side_effect=httpx.ReadError)

    assert_error(client.post(URL, json=body()), 502, "backend_error")


def test_generation_timeout(client, ollama):
    async def never_reply(request):
        await asyncio.sleep(30)

    ollama.post("/api/chat").mock(side_effect=never_reply)
    client.app.state.settings.generation_timeout_s = 0.05

    assert_error(client.post(URL, json=body()), 504, "generation_timeout")


@pytest.mark.parametrize("error", [httpx.ConnectError, httpx.ConnectTimeout])
def test_backend_unavailable(client, ollama, error):
    ollama.post("/api/chat").mock(side_effect=error)

    assert_error(client.post(URL, json=body()), 503, "backend_unavailable")


def test_framework_errors_use_same_format(client):
    assert_error(client.get("/missing"), 404, "not_found")
    assert_error(client.get(URL), 405, "method_not_allowed")


def test_unexpected_error(client, ollama):
    ollama.post("/api/chat").mock(side_effect=RuntimeError("secret detail"))

    response = client.post(URL, json=body())

    assert_error(response, 500, "internal_error")
    assert "secret detail" not in response.text
