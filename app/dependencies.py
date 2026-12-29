"""Objects shared by the routers, created once in app.main."""

from typing import Annotated, Any

from fastapi import Depends, Request

from app.backends.base import ChatBackend
from app.config import Settings


def get_settings(request: Request) -> Settings:
    return request.app.state.settings


def get_backend(request: Request) -> ChatBackend:
    return request.app.state.backend


def get_record(request: Request) -> dict[str, Any]:
    """Return the log record of this request."""
    return request.state.record


SettingsDep = Annotated[Settings, Depends(get_settings)]
BackendDep = Annotated[ChatBackend, Depends(get_backend)]
RecordDep = Annotated[dict[str, Any], Depends(get_record)]
