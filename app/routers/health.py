from fastapi import APIRouter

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
    if not await backend.has_model(settings.model_chat_default):
        raise APIError(503, "backend_unavailable", "The model is not downloaded.")
    return {"status": "ok"}
