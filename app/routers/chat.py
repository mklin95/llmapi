import time
import uuid
from contextlib import aclosing

from fastapi import APIRouter, Depends, Request
from fastapi.responses import Response

from app.auth import require_api_key
from app.backends.base import ChatChunk, ChatOptions
from app.dependencies import BackendDep, RecordDep, SettingsDep
from app.errors import APIError
from app.generation import cancel_on_disconnect, generate
from app.schemas import (
    AssistantMessage,
    ChatCompletionRequest,
    ChatCompletionResponse,
    Choice,
    Usage,
)
from app.streaming import EventStreamResponse, to_sse

router = APIRouter(dependencies=[Depends(require_api_key)])


@router.post("/v1/chat/completions", response_model=ChatCompletionResponse)
async def create_chat_completion(
    body: ChatCompletionRequest,
    request: Request,
    settings: SettingsDep,
    backend: BackendDep,
    record: RecordDep,
) -> ChatCompletionResponse | Response:
    input_chars = sum(len(message.content) for message in body.messages)
    record.update(stream=body.stream, input_chars=input_chars)

    backend_model = settings.models.get(body.model)
    if backend_model is None:
        raise APIError(404, "model_not_found", "The requested model does not exist.")
    if input_chars > settings.max_input_chars:
        raise APIError(
            413,
            "input_too_long",
            f"Message content exceeds {settings.max_input_chars} characters in total.",
        )

    completion_id = f"chatcmpl-{uuid.uuid4().hex}"
    created = int(time.time())
    chunks = generate(
        backend.stream_chat(
            backend_model,
            [message.model_dump(mode="json") for message in body.messages],
            ChatOptions(
                max_tokens=body.max_tokens,
                temperature=body.temperature,
                top_p=body.top_p,
            ),
        ),
        limiter=request.app.state.limiter,
        timeout_s=settings.generation_timeout_s,
        record=record,
    )

    if body.stream:
        # Wait for the first chunk before sending status 200, so that earlier
        # failures still get a proper error status.
        first = await cancel_on_disconnect(request, anext(chunks))
        events = to_sse(
            first,
            chunks,
            completion_id=completion_id,
            created=created,
            model=body.model,
            record=record,
        )
        # The margin lets a generation timeout be reported before this limit.
        return EventStreamResponse(
            events, source=chunks, send_timeout_s=settings.generation_timeout_s + 5
        )

    async def collect() -> list[ChatChunk]:
        async with aclosing(chunks):
            return [chunk async for chunk in chunks]

    parts = await cancel_on_disconnect(request, collect())
    final = parts[-1]
    return ChatCompletionResponse(
        id=completion_id,
        created=created,
        model=body.model,
        choices=[
            Choice(
                message=AssistantMessage(content="".join(p.content for p in parts)),
                finish_reason=final.finish_reason,
            )
        ],
        usage=Usage(
            prompt_tokens=final.usage.prompt_tokens,
            completion_tokens=final.usage.completion_tokens,
            total_tokens=final.usage.prompt_tokens + final.usage.completion_tokens,
        ),
    )
