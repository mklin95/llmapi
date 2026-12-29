from fastapi import APIRouter, Depends

from app.auth import require_api_key
from app.dependencies import SettingsDep
from app.schemas import Model, ModelList

router = APIRouter(dependencies=[Depends(require_api_key)])


@router.get("/v1/models")
async def list_models(settings: SettingsDep) -> ModelList:
    return ModelList(data=[Model(id=alias) for alias in settings.models])
