# llmapi

A self-hosted, OpenAI-compatible chat API that serves a local large language model from a single 8 GB consumer GPU.

> **Status: design phase.** The specification is in draft (v0.1) and no service code has been written yet. This README describes the intended design; see the [roadmap](#roadmap) for progress.

## Overview

llmapi puts a FastAPI gateway in front of [Ollama](https://ollama.com). Ollama runs the model; the gateway adds authentication, input validation, queueing, and a stable API, so the model or inference engine can change without affecting clients.

The project is also a learning exercise in GPU container deployment, asynchronous APIs, streaming, concurrency control, and service operations.

### Planned features

- Chat completions, streaming (SSE) and non-streaming, using a subset of the OpenAI API
- API key authentication with hashed keys
- Bounded request queue that rejects excess load with a clear error
- Liveness and readiness checks, structured JSON logs, and basic metrics
- Deployment with Docker Compose, and CI that needs no GPU

RAG, user registration, billing, multi-GPU serving, fine-tuning, and image or audio input are out of scope for this version.

## Architecture

```text
Client (curl / OpenAI SDK / web)
   |  HTTP + Bearer API key, 127.0.0.1:8000
   v
+-- Docker Compose -------------------------------+
|  api (FastAPI)                                  |
|    authenticate -> validate -> queue -> stream  |
|      |  internal network only                   |
|      v                                          |
|  ollama (GPU) -- volume: model files            |
+-------------------------------------------------+
```

Ollama has no built-in API key authentication and exposes model management endpoints, so its port is never published. The API binds to `127.0.0.1` by default.

## Technology

| Area | Choice |
|---|---|
| Language | Python 3.13, managed with `uv` |
| Web framework | FastAPI, Pydantic v2 |
| HTTP client | httpx |
| Inference engine | Ollama |
| Proposed model | Gemma 4 E4B QAT (`gemma4:e4b-it-qat`), subject to benchmarking in M1 |
| Testing and quality | pytest, respx, ruff, GitHub Actions |

**Target environment:** Ubuntu 26.04, Docker Compose, and an NVIDIA GTX 1080 (8 GB) with driver 580 and CUDA 12. Pascal GPUs are not supported by CUDA 13, so CUDA 13-only dependencies cannot be used.

## API

| Endpoint | Auth | Purpose |
|---|---|---|
| `POST /v1/chat/completions` | Yes | Create a chat completion |
| `GET /v1/models` | Yes | List available models |
| `GET /healthz` | No | Check that the API process is alive |
| `GET /readyz` | No | Check that Ollama is reachable and the model is downloaded |

Example request, once the service is implemented:

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Authorization: Bearer $LLM_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"model": "chat-default", "messages": [{"role": "user", "content": "What is ACID?"}]}'
```

`chat-default` is an alias that the server maps to the configured model. Unsupported request fields are rejected with status 422.

## Roadmap

- [ ] **M1: Inference baseline.** Run Ollama on the GPU, benchmark candidate models, and select one
- [ ] **M2: Minimal API.** Non-streaming completions, health checks, error format, and tests
- [ ] **M3: Streaming.** SSE output, cancellation on client disconnect, and generation timeouts
- [ ] **M4: Protection.** API keys, concurrency and queue limits, and JSON logging
- [ ] **M5: Deployment and operations.** Non-root image, CI, metrics, and a troubleshooting guide

Setup and development instructions will be added as each milestone is completed.
