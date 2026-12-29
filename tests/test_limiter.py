import asyncio
import json

import httpx
import pytest

from app.backends.base import ChatChunk
from app.errors import APIError
from app.limiter import Limiter
from app.streaming import EventStreamResponse
from tests.conftest import API_KEY

URL = "/v1/chat/completions"
HEADERS = {"Authorization": f"Bearer {API_KEY}"}


def body(**fields):
    messages = [{"role": "user", "content": "Hi"}]
    return {"model": "chat-default", "messages": messages, **fields}


class FakeOllama:
    """Count active generations. Each one lasts until `finish` is set."""

    def __init__(self, router):
        self.active = self.peak = self.total = 0
        self.finish = asyncio.Event()
        router.post("/api/chat").mock(side_effect=self.reply)

    async def reply(self, request):
        return httpx.Response(200, stream=FakeReply(self))


class FakeReply(httpx.AsyncByteStream):
    def __init__(self, server):
        self.server = server

    async def __aiter__(self):
        self.server.total += 1
        self.server.active += 1
        self.server.peak = max(self.server.peak, self.server.active)
        try:
            yield b'{"message": {"content": "Hi"}, "done": false}\n'
            await self.server.finish.wait()
            await asyncio.sleep(0.01)
            yield b'{"message": {"content": ""}, "done": true, "done_reason": "stop"}\n'
        finally:
            self.server.active -= 1


async def wait_until(condition):
    async with asyncio.timeout(5):
        while not condition():  # noqa: ASYNC110
            await asyncio.sleep(0.001)


def asgi_client(app):
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app), base_url="http://test", headers=HEADERS
    )


async def disconnect_when(app, payload, condition):
    """Send a request, then close the connection once the condition is true."""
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
    requests = [{"type": "http.request", "body": json.dumps(payload).encode()}]

    async def receive():
        if requests:
            return requests.pop()
        await wait_until(condition)
        return {"type": "http.disconnect"}

    async def send(message):
        pass

    async with asyncio.timeout(5):
        await app(scope, receive, send)


@pytest.mark.parametrize("stream", [False, True])
def test_five_requests_at_once(client, ollama, stream):
    async def run():
        server = FakeOllama(ollama)
        async with asgi_client(client.app) as http:
            tasks = [
                asyncio.create_task(http.post(URL, json=body(stream=stream)))
                for _ in range(5)
            ]
            await wait_until(lambda: any(task.done() for task in tasks))
            rejected = [task for task in tasks if task.done()]
            server.finish.set()
            responses = await asyncio.gather(*tasks)

            assert len(rejected) == 1
            assert sorted(r.status_code for r in responses) == [200] * 4 + [429]
            response = rejected[0].result()
            assert int(response.headers["retry-after"]) > 0
            error = response.json()["error"]
            assert error["type"] == "rate_limit_error"
            assert error["code"] == "queue_full"
            assert (server.total, server.peak) == (4, 1)

            # Every slot was released, so the service accepts requests again.
            assert (await http.post(URL, json=body(stream=stream))).status_code == 200

    asyncio.run(run())


def test_slot_is_released_after_backend_error(client, ollama):
    ollama.post("/api/chat").respond(500)

    statuses = [client.post(URL, json=body()).status_code for _ in range(6)]

    assert statuses == [502] * 6


@pytest.mark.parametrize("stream", [False, True])
def test_disconnect_while_generating_releases_slot(client, ollama, stream):
    async def run():
        server = FakeOllama(ollama)
        payload = body(stream=stream)
        await disconnect_when(client.app, payload, lambda: server.active == 1)
        assert server.active == 0
        server.finish.set()
        async with asgi_client(client.app) as http:
            assert (await http.post(URL, json=body())).status_code == 200

    asyncio.run(run())


def test_disconnect_while_queued_frees_the_place(client, ollama):
    async def run():
        server = FakeOllama(ollama)
        limiter = client.app.state.limiter
        async with asgi_client(client.app) as http:
            running = asyncio.create_task(http.post(URL, json=body()))
            await wait_until(lambda: server.active == 1)

            await disconnect_when(client.app, body(), lambda: limiter._waiting == 1)

            assert limiter._waiting == 0
            server.finish.set()
            assert (await running).status_code == 200
            assert server.total == 1

    asyncio.run(run())


def test_client_that_stops_reading_loses_its_slot():
    async def run():
        limiter = Limiter(max_concurrency=1, max_queue=3, queue_timeout_s=5)

        async def source():
            async with limiter.slot():
                yield ChatChunk(content="Hi")

        async def events():
            yield "data: ...\n\n"

        async def hang(*args):
            await asyncio.sleep(30)

        chunks = source()
        await anext(chunks)
        response = EventStreamResponse(events(), chunks, send_timeout_s=0.02)
        record = {}
        scope = {
            "type": "http",
            "asgi": {"spec_version": "2.3"},
            "state": {"record": record},
        }
        await response(scope, receive=hang, send=hang)

        assert record["error"] == "client_stalled"
        async with asyncio.timeout(1), limiter.slot():
            pass

    asyncio.run(run())


def test_queue_timeout():
    async def run():
        limiter = Limiter(max_concurrency=1, max_queue=3, queue_timeout_s=0.02)
        async with limiter.slot():
            with pytest.raises(APIError) as error:
                async with limiter.slot():
                    pass
        assert (error.value.status, error.value.code) == (503, "queue_timeout")
        async with limiter.slot():  # The timed-out request left no trace.
            pass

    asyncio.run(run())


def test_first_come_first_served():
    async def run():
        limiter = Limiter(max_concurrency=1, max_queue=3, queue_timeout_s=5)
        order = []

        async def work(number):
            async with limiter.slot():
                order.append(number)
                await asyncio.sleep(0.001)

        await asyncio.gather(*(work(number) for number in range(4)))
        assert order == [0, 1, 2, 3]

    asyncio.run(run())
