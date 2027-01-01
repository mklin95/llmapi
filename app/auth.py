"""API key authentication. Run `python -m app.auth` to create a key."""

import hashlib
import hmac
import secrets
from typing import Annotated

from fastapi import Depends
from fastapi.security import APIKeyHeader, HTTPAuthorizationCredentials, HTTPBearer

from app.dependencies import SettingsDep
from app.errors import APIError

bearer = HTTPBearer(auto_error=False)
api_key_header = APIKeyHeader(name="api-key", auto_error=False)


def hash_key(key: str) -> str:
    # A plain hash is safe only because keys are long and random. Passwords
    # chosen by people would need a slow, salted hash instead.
    return hashlib.sha256(key.encode()).hexdigest()


async def require_api_key(
    settings: SettingsDep,
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)],
    header_key: Annotated[str | None, Depends(api_key_header)],
) -> None:
    """Accept a key as `api-key: <key>` (Azure) or `Authorization: Bearer <key>`."""
    # If both are sent, only api-key counts, so a wrong one is never hidden.
    if header_key is None and credentials:
        header_key = credentials.credentials
    digest = hash_key(header_key) if header_key else ""
    # Compare with every hash in constant time to avoid leaking timing details.
    matches = [hmac.compare_digest(digest, item) for item in settings.api_key_hashes]
    if not any(matches):
        raise APIError(
            401,
            "invalid_api_key",
            "Missing or invalid API key.",
            headers={"WWW-Authenticate": "Bearer"},
        )


if __name__ == "__main__":
    new_key = f"sk-{secrets.token_urlsafe(32)}"
    print(f"API key (shown once, give it to the client): {new_key}")
    print(f"Hash (add it to API_KEY_HASHES in .env):     {hash_key(new_key)}")
