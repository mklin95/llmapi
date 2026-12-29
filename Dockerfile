# Stage 1: install the dependencies. This stage is not part of the final image.
FROM python:3.13.18-slim AS builder

COPY --from=ghcr.io/astral-sh/uv:0.14.0 /uv /bin/uv

WORKDIR /srv
ENV UV_PYTHON_DOWNLOADS=never UV_COMPILE_BYTECODE=1

COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-cache

# Stage 2: the runtime image, without uv. The Python version must match stage 1.
FROM python:3.13.18-slim

WORKDIR /srv
ENV PATH="/srv/.venv/bin:$PATH"

COPY --from=builder /srv/.venv ./.venv
COPY app ./app

USER nobody
EXPOSE 8000
# Keep a single worker: the request queue lives in process memory.
CMD ["uvicorn", "app.main:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000", \
     "--no-access-log", "--log-config", "app/log_config.json"]
