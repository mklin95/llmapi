import json
import logging

import httpx
import pytest

from app.request_log import JsonFormatter
from tests.conftest import API_KEY

URL = "/v1/chat/completions"
QUESTION = "private question"
ANSWER = "private answer"
REPLY = [
    {"message": {"content": ANSWER}, "done": False},
    {
        "message": {"content": ""},
        "done": True,
        "done_reason": "stop",
        "prompt_eval_count": 12,
        "eval_count": 30,
        "eval_duration": 500_000_000,
    },
]


def body(**fields):
    messages = [{"role": "user", "content": QUESTION}]
    return {"model": "chat-default", "messages": messages, **fields}


@pytest.fixture
def log(caplog):
    """Return the parsed request log lines after checking for private data."""
    caplog.set_level(logging.DEBUG)

    def read():
        lines = [JsonFormatter().format(record) for record in caplog.records]
        for line in lines:
            assert "\n" not in line
            for private in (QUESTION, ANSWER, API_KEY, "sk-wrong"):
                assert private not in line
        records = [json.loads(line) for line in lines]
        return [record for record in records if record["message"] == "request"]

    return read


@pytest.mark.parametrize("stream", [False, True])
def test_successful_request(client, ollama, log, stream):
    text = "".join(json.dumps(line) + "\n" for line in REPLY)
    ollama.post("/api/chat").respond(text=text)

    client.post(URL, json=body(stream=stream))

    [record] = log()
    assert record.pop("request_id").startswith("req_")
    for field in ("time", "duration_s", "queue_s", "first_token_s"):
        assert record.pop(field) is not None
    assert record == {
        "level": "INFO",
        "message": "request",
        "method": "POST",
        "path": URL,
        "status": 200,
        "stream": stream,
        "input_chars": len(QUESTION),
        "finish_reason": "stop",
        "prompt_tokens": 12,
        "completion_tokens": 30,
        "tokens_per_s": 60.0,
    }


def test_error_can_be_found_by_request_id(client, ollama, log):
    ollama.post("/api/chat").mock(side_effect=httpx.ConnectError("refused"))

    response = client.post(URL, json=body())

    [record] = log()
    assert record["request_id"] == response.json()["error"]["request_id"]
    assert (record["level"], record["status"]) == ("ERROR", 503)
    assert record["error"] == "backend_unavailable"
    assert "refused" in record["detail"]


def test_error_during_stream_is_logged_as_error(client, ollama, log):
    ollama.post("/api/chat").respond(text=json.dumps(REPLY[0]) + "\n")

    client.post(URL, json=body(stream=True))

    [record] = log()
    assert (record["level"], record["status"]) == ("ERROR", 200)
    assert record["error"] == "backend_error"


def test_unexpected_error_hides_its_message(client, ollama, log):
    ollama.post("/api/chat").mock(side_effect=RuntimeError(QUESTION))

    assert client.post(URL, json=body()).status_code == 500

    [record] = log()
    assert record["detail"] == "RuntimeError"
    assert any("ollama.py" in line for line in record["traceback"])


def test_rejected_requests(client, log):
    client.post(URL, json=body(), headers={"Authorization": "Bearer sk-wrong"})
    client.post(URL, json={"messages": QUESTION})

    records = log()
    assert [r["error"] for r in records] == ["invalid_api_key", "invalid_request"]
    assert {r["level"] for r in records} == {"INFO"}


def test_health_checks_are_debug_only(client, log):
    client.get("/healthz")

    assert [record["level"] for record in log()] == ["DEBUG"]
