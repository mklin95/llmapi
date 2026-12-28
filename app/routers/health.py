from fastapi import APIRouter

from app.backends.base import BackendError, BackendUnavailableError
from app.dependencies import BackendDep, SettingsDep
from app.errors import APIError

router = APIRouter()


@router.get("/healthz")
async def healthz() -> dict[str, str]:
    """Report that the API process is alive, without checking Ollama."""
    return {"status": "ok"}


@router.get("/readyz")
async def readyz(settings: SettingsDep, backend: BackendDep) -> dict[str, str]:
    """Report whether chat requests can be served."""
    try:
        downloaded = await backend.has_model(settings.model_chat_default)
    except BackendError as exc:
        raise BackendUnavailableError(str(exc)) from exc
    if not downloaded:
        raise APIError(503, "backend_unavailable", "The model is not downloaded.")
    return {"status": "ok"}
