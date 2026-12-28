import time
import uuid

from fastapi import APIRouter

from app.dependencies import BackendDep, SettingsDep
from app.errors import APIError
from app.schemas import (
    AssistantMessage,
    ChatCompletionRequest,
    ChatCompletionResponse,
    Choice,
    Usage,
)

router = APIRouter()


@router.post("/v1/chat/completions")
async def create_chat_completion(
    request: ChatCompletionRequest, settings: SettingsDep, backend: BackendDep
) -> ChatCompletionResponse:
    if request.stream:
        raise APIError(422, "invalid_request", "stream: streaming is not supported yet")
    backend_model = settings.models.get(request.model)
    if backend_model is None:
        raise APIError(404, "model_not_found", "The requested model does not exist.")
    if sum(len(m.content) for m in request.messages) > settings.max_input_chars:
        raise APIError(
            413,
            "input_too_long",
            f"Message content exceeds {settings.max_input_chars} characters in total.",
        )

    result = await backend.chat(
        backend_model,
        [message.model_dump(mode="json") for message in request.messages],
        max_tokens=request.max_tokens,
        temperature=request.temperature,
        top_p=request.top_p,
    )
    return ChatCompletionResponse(
        id=f"chatcmpl-{uuid.uuid4().hex}",
        created=int(time.time()),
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
