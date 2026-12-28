import asyncio
import time
import uuid

from fastapi import APIRouter
from fastapi.responses import Response

from app.backends.base import ChatOptions, GenerationTimeoutError
from app.dependencies import BackendDep, SettingsDep
from app.errors import APIError
from app.schemas import (
    AssistantMessage,
    ChatCompletionRequest,
    ChatCompletionResponse,
    Choice,
    Usage,
)
from app.streaming import EventStreamResponse, to_sse, with_deadline

router = APIRouter()


@router.post("/v1/chat/completions", response_model=ChatCompletionResponse)
async def create_chat_completion(
    request: ChatCompletionRequest, settings: SettingsDep, backend: BackendDep
) -> ChatCompletionResponse | Response:
    backend_model = settings.models.get(request.model)
    if backend_model is None:
        raise APIError(404, "model_not_found", "The requested model does not exist.")
    if sum(len(m.content) for m in request.messages) > settings.max_input_chars:
        raise APIError(
            413,
            "input_too_long",
            f"Message content exceeds {settings.max_input_chars} characters in total.",
        )

    completion_id = f"chatcmpl-{uuid.uuid4().hex}"
    created = int(time.time())
    deadline = asyncio.get_running_loop().time() + settings.generation_timeout_s
    messages = [message.model_dump(mode="json") for message in request.messages]
    options = ChatOptions(
        max_tokens=request.max_tokens,
        temperature=request.temperature,
        top_p=request.top_p,
    )

    if request.stream:
        chunks = with_deadline(
            backend.stream_chat(backend_model, messages, options), deadline
        )
        # Wait for the first chunk before sending status 200, so that earlier
        # failures still get a proper error status.
        first = await anext(chunks)
        events = to_sse(
            first,
            chunks,
            completion_id=completion_id,
            created=created,
            model=request.model,
        )
        return EventStreamResponse(events, source=chunks)

    try:
        async with asyncio.timeout_at(deadline):
            result = await backend.chat(backend_model, messages, options)
    except TimeoutError as exc:
        raise GenerationTimeoutError("Generation timed out") from exc
    return ChatCompletionResponse(
        id=completion_id,
        created=created,
        model=request.model,
        choices=[
            Choice(
                message=AssistantMessage(content=result.content),
                finish_reason=result.finish_reason,
            )
        ],
        usage=Usage(
            prompt_tokens=result.prompt_tokens,
            completion_tokens=result.completion_tokens,
            total_tokens=result.prompt_tokens + result.completion_tokens,
        ),
    )
