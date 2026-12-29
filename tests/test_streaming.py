import asyncio
import json

import httpx
import pytest
from openai import OpenAI

from tests.conftest import API_KEY

URL = "/v1/chat/completions"
REQUEST = {
    "model": "chat-default",
    "messages": [{"role": "user", "content": "Hi"}],
    "stream": True,
}


def ndjson(content="", **fields):
    line = {"message": {"role": "assistant", "content": content}, "done": False}
    return json.dumps({**line, **fields}, ensure_ascii=False).encode() + b"\n"


HELLO = ndjson("你好")
WORLD = ndjson("\n世界")
STOP = ndjson(done=True, done_reason="stop")


class FakeStream(httpx.AsyncByteStream):
    """Ollama reply that yields bytes, raises exceptions, or hangs on None."""

    def __init__(self, *steps):
        self.steps = steps
        self.closed = False

    async def __aiter__(self):
        for step in self.steps:
            if step is None:
                await asyncio.sleep(30)
            elif isinstance(step, Exception):
                raise step
            else:
                yield step

    async def aclose(self):
        self.closed = True


def mock_stream(ollama, *steps):
    stream = FakeStream(*steps)
    ollama.post("/api/chat").mock(return_value=httpx.Response(200, stream=stream))
    return stream


def read_events(response):
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.text.endswith("\n\n")
    events = response.text.removesuffix("\n\n").split("\n\n")
    assert all(event.startswith("data: ") for event in events)
    return [event.removeprefix("data: ") for event in events]


def test_stream_format(client, ollama):
    stream = mock_stream(ollama, HELLO, WORLD, STOP)

    *events, done = read_events(client.post(URL, json=REQUEST))

    assert done == "[DONE]"
    chunks = [json.loads(event) for event in events]
    assert [chunk["choices"] for chunk in chunks] == [
        [{"index": 0, "delta": {"content": "你好"}, "finish_reason": None}],
        [{"index": 0, "delta": {"content": "\n世界"}, "finish_reason": None}],
        [{"index": 0, "delta": {}, "finish_reason": "stop"}],
    ]
    assert len({(c["id"], c["created"]) for c in chunks}) == 1
    assert {c["object"] for c in chunks} == {"chat.completion.chunk"}
    assert {c["model"] for c in chunks} == {"chat-default"}
    assert stream.closed


def test_lines_split_across_network_packets(client, ollama):
    data = HELLO + WORLD + STOP
    # Cutting every 5 bytes also splits multi-byte characters.
    mock_stream(ollama, *(data[i : i + 5] for i in range(0, len(data), 5)))

    events = read_events(client.post(URL, json=REQUEST))

    assert len(events) == 4
    assert json.loads(events[0])["choices"][0]["delta"] == {"content": "你好"}


def test_stream_reports_token_limit(client, ollama):
    mock_stream(ollama, HELLO, ndjson(done=True, done_reason="length"))

    events = read_events(client.post(URL, json=REQUEST))

    assert json.loads(events[-2])["choices"][0]["finish_reason"] == "length"


@pytest.mark.parametrize(
    ("failure", "status", "code"),
    [
        ({"side_effect": httpx.ConnectError}, 503, "backend_unavailable"),
        ({"return_value": httpx.Response(404)}, 502, "backend_error"),
        ({"return_value": httpx.Response(200, text="oops\n")}, 502, "backend_error"),
        ({"return_value": httpx.Response(200)}, 502, "backend_error"),
    ],
    ids=["down", "http-404", "not-json", "empty"],
)
def test_error_before_first_chunk_has_http_status(
    client, ollama, failure, status, code
):
    ollama.post("/api/chat").mock(**failure)

    response = client.post(URL, json=REQUEST)

    assert response.status_code == status
    assert response.json()["error"]["code"] == code


def test_timeout_before_first_chunk(client, ollama):
    stream = mock_stream(ollama, None)
    client.app.state.settings.generation_timeout_s = 0.05

    response = client.post(URL, json=REQUEST)

    assert response.status_code == 504
    assert response.json()["error"]["code"] == "generation_timeout"
    assert stream.closed


@pytest.mark.parametrize(
    ("steps", "code"),
    [
        ([httpx.ReadError("secret detail")], "backend_error"),
        ([b'{"error": "secret detail"}\n'], "backend_error"),
        ([], "backend_error"),
        ([None], "generation_timeout"),
        ([RuntimeError("secret detail")], "internal_error"),
    ],
    ids=["connection-lost", "ollama-error", "truncated", "timeout", "unexpected"],
)
def test_error_after_first_chunk_is_an_event(client, ollama, steps, code):
    stream = mock_stream(ollama, HELLO, *steps)
    client.app.state.settings.generation_timeout_s = 0.2

    response = client.post(URL, json=REQUEST)
    events = read_events(response)

    assert len(events) == 2
    assert json.loads(events[1])["error"]["code"] == code
    assert "secret detail" not in response.text
    assert stream.closed


@pytest.mark.parametrize("next_step", [None, WORLD], ids=["waiting", "sending"])
def test_client_disconnect_stops_ollama(client, ollama, next_step):
    """Drive the ASGI app directly, because TestClient cannot disconnect."""
    stream = mock_stream(ollama, HELLO, *[next_step] * 100)
    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "http_version": "1.1",
        "method": "POST",
        "path": URL,
        "query_string": b"",
        "headers": [
            (b"content-type", b"application/json"),
            (b"authorization", f"Bearer {API_KEY}".encode()),
        ],
    }

    async def run():
        disconnected = asyncio.Event()
        requests = [{"type": "http.request", "body": json.dumps(REQUEST).encode()}]

        async def receive():
            if requests:
                return requests.pop()
            await disconnected.wait()
            return {"type": "http.disconnect"}

        async def send(message):
            if message.get("body"):
                disconnected.set()
                if next_step is not None:
                    await asyncio.sleep(30)  # A client that stopped reading.

        async with asyncio.timeout(5):
            await client.app(scope, receive, send)
        # Checked inside the loop: closing must not depend on garbage collection.
        assert stream.closed

    asyncio.run(run())


def test_openai_sdk(client, ollama):
    sdk = OpenAI(api_key=API_KEY, base_url="http://testserver/v1", http_client=client)

    mock_stream(ollama, HELLO, WORLD, STOP)
    stream = sdk.chat.completions.create(**REQUEST)
    chunks = [chunk.choices[0] for chunk in stream]

    assert "".join(c.delta.content or "" for c in chunks) == "你好\n世界"
    assert chunks[-1].finish_reason == "stop"

    assert [model.id for model in sdk.models.list()] == ["chat-default"]
