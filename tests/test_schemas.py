"""Validation rules for the chat completion request."""

import pytest
from pydantic import ValidationError

from app.schemas import ChatCompletionRequest

USER_MESSAGE = {"role": "user", "content": "Hi"}


def build(**fields) -> ChatCompletionRequest:
    return ChatCompletionRequest.model_validate(
        {"model": "chat-default", "messages": [USER_MESSAGE], **fields}
    )


def test_defaults():
    request = build()
    assert request.stream is False
    assert request.max_tokens == 512
    assert request.temperature == 0.7
    assert request.top_p == 0.95


@pytest.mark.parametrize(
    "fields",
    [
        {"max_tokens": 1},
        {"max_tokens": 2048},
        {"temperature": 0},
        {"temperature": 2},
        {"top_p": 0.01},
        {"top_p": 1},
        {"messages": [USER_MESSAGE] * 50},
        {"messages": [{"role": "system", "content": "Hi"}]},
        {"messages": [{"role": "assistant", "content": "Hi"}]},
    ],
    ids=str,
)
def test_accepts_valid_values(fields):
    build(**fields)


@pytest.mark.parametrize(
    "fields",
    [
        {"max_tokens": 0},
        {"max_tokens": 2049},
        {"temperature": -0.1},
        {"temperature": 2.1},
        {"top_p": 0},
        {"top_p": 1.1},
        {"messages": []},
        {"messages": [{"role": "tool", "content": "Hi"}]},
        {"messages": [{"role": "user"}]},
        {"messages": [{**USER_MESSAGE, "name": "unknown field"}]},
        {"temprature": 0.5},
    ],
    ids=str,
)
def test_rejects_invalid_values(fields):
    with pytest.raises(ValidationError):
        build(**fields)


def test_rejects_more_than_50_messages():
    with pytest.raises(ValidationError):
        build(messages=[USER_MESSAGE] * 51)


@pytest.mark.parametrize("missing", ["model", "messages"])
def test_requires_field(missing):
    fields = {"model": "chat-default", "messages": [USER_MESSAGE]}
    del fields[missing]
    with pytest.raises(ValidationError):
        ChatCompletionRequest.model_validate(fields)
