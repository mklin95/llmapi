# llmapi

A self-hosted, OpenAI-compatible chat API that serves a local Large Language Model (LLM) from a single consumer GPU.

> **Status: early development.** The inference baseline (M1), a minimal API (M2), and streaming (M3) are complete. API keys and queueing are planned; see the [roadmap](#roadmap) for progress.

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
| Default model | Gemma 4 E4B QAT (`gemma4:e4b-it-qat`), selected in [M1](#m1-inference-baseline) |
| Testing and quality | pytest, respx, ruff, GitHub Actions |

**Target environment:** Ubuntu 26.04, Docker Compose, and an NVIDIA GTX 1080 Ti (11 GB) with driver 580 and CUDA 12. Pascal GPUs are not supported by CUDA 13, so CUDA 13-only dependencies cannot be used.

## API

| Endpoint | Auth | Purpose |
|---|---|---|
| `POST /v1/chat/completions` | Yes | Create a chat completion |
| `GET /v1/models` (planned) | Yes | List available models |
| `GET /healthz` | No | Check that the API process is alive |
| `GET /readyz` | No | Check that Ollama is reachable and the model is downloaded |

API keys will be enforced from M4. Until then, all endpoints are unauthenticated, so keep the API bound to `127.0.0.1`.

Example request:

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "chat-default", "messages": [{"role": "user", "content": "What is ACID?"}]}'
```

`chat-default` is an alias that the server maps to the configured model. Unsupported request fields are rejected with status 422.

## Roadmap

- [x] **[M1: Inference baseline](#m1-inference-baseline).** Run Ollama on the GPU, benchmark candidate models, and select one
- [x] **[M2: Minimal API](#m2-minimal-api).** Non-streaming completions, health checks, error format, and tests
- [x] **[M3: Streaming](#m3-streaming).** SSE output, cancellation on client disconnect, and generation timeouts
- [ ] **M4: Protection.** API keys, concurrency and queue limits, and JSON logging
- [ ] **M5: Deployment and operations.** Non-root image, CI, metrics, and a troubleshooting guide

Setup and development instructions will be added as each milestone is completed.

## M1: Inference baseline

**Goal:** choose a default model that runs entirely on a GTX 1080 Ti (11 GB), generates at least 30 tokens/s, and answers well in Traditional Chinese (Taiwan).

**Result:** `gemma4:e4b-it-qat` was selected. Its quality score was close to that of the 12B model, at about twice the speed and roughly half the VRAM.

### Running the experiment

Prerequisites: Docker Compose, the NVIDIA Container Toolkit, and Python 3.11 or later. The scripts use only the Python standard library.

1. Start Ollama. The development override publishes it on `127.0.0.1:11434` only.

   ```bash
   docker volume create ollama
   docker compose -f compose.yaml -f compose.dev.yaml up -d --wait
   ```

2. Download the candidate models (about 18 GB in total).

   ```bash
   docker compose exec ollama ollama pull gemma4:e4b-it-qat
   docker compose exec ollama ollama pull gemma4:12b-it-qat
   docker compose exec ollama ollama pull granite3.3:8b
   ```

3. Measure speed and VRAM, then repeat with a larger context.

   ```bash
   python3 eval/benchmark.py
   python3 eval/benchmark.py --models gemma4:e4b-it-qat --num-ctx 16384
   ```

4. Generate the answers, score them blind, and reveal the model names.

   ```bash
   python3 eval/blind.py generate
   python3 eval/blind.py score
   python3 eval/blind.py reveal
   ```

This repository already contains the recorded answers and scores, so `generate` stops rather than overwrite them. To start a new evaluation, run `generate --force`, which **discards the existing answers and scores**. Scoring saves after each question and can be resumed by running `score` again.

### Experiment design

**Performance.** Each model is loaded onto an empty GPU, warmed up, and given three runs of up to 512 output tokens at temperature 0. The input is 400 to 620 tokens, depending on the model's tokenizer. Each prompt starts with a unique line to prevent prompt cache reuse. Speed and time to first token are medians; VRAM is the increase over the idle GPU.

**Answer quality.** [`eval/questions.toml`](eval/questions.toml) contains 20 short questions in Traditional Chinese, five per category:

| Category | What it tests | Topics |
|---|---|---|
| `database` | Core concepts and SQL | ACID, primary and foreign keys, anti-join query, index costs, SQL injection |
| `programming` | Code reasoning and fundamentals | List references, mutable defaults, second-largest value, HTTP 401 and 403, binary search |
| `summarization` | Faithfulness and following length or format limits | One-sentence summary, action items, missing information, three bullet points, executive summary |
| `taiwan` | Local knowledge and vocabulary | Highest mountain, five branches of government, receipt lottery, Taiwanese terms, landlocked county |

Each question has four fields: `id`, `category`, `prompt`, and `must_mention`. The last one lists the points a good answer should cover. It guides the scorer and is never sent to the model.

All models receive the same prompts at temperature 0, with a limit of 1,024 output tokens. Answers are shuffled for each question and shown as A, B, and C. One person scores each answer from 1 to 5, and model names stay hidden until every question is scored.

### Results

**Performance** at a context length of 8,192 tokens:

| Model | Tokens/s | First token (s) | On GPU | VRAM (MiB) |
|---|---|---|---|---|
| **`gemma4:e4b-it-qat`** | **63.0** | **0.21** | 100% | **4,494** |
| `gemma4:12b-it-qat` | 30.0 | 0.93 | 100% | 8,180 |
| `granite3.3:8b` | 39.7 | 0.95 | 100% | 6,400 |

**Answer quality**, as mean scores out of 5:

| Model | Database | Programming | Summarization | Taiwan | Overall |
|---|---|---|---|---|---|
| **`gemma4:e4b-it-qat`** | 4.40 | **5.00** | 4.20 | **3.20** | 4.20 |
| `gemma4:12b-it-qat` | **4.80** | **5.00** | 4.40 | 3.00 | **4.30** |
| `granite3.3:8b` | 4.60 | 3.80 | **4.80** | 2.20 | 3.85 |

**Effect of context length** on `gemma4:e4b-it-qat`, with GPU buffer sizes taken from the Ollama log:

| Context | Tokens/s | VRAM (MiB) | Model weights (MiB) | KV cache (MiB) |
|---|---|---|---|---|
| 8,192 | 63.0 | 4,494 | 2,696 | 188 |
| 16,384 | 64.5 | 4,634 | 2,696 | 316 |

### Findings

- **E4B offers the best balance.** The 12B model scored only 0.10 higher overall, with identical scores on 15 of 20 questions, and its speed only just meets the 30 tokens/s target.
- **Granite was strongest at summarization but weaker at code.** It scored 2 out of 5 on two basic Python questions.
- **Local knowledge is a weakness of all three models.** Each scored 1 out of 5 on the receipt lottery and landlocked county questions, so factual answers about Taiwan need to be verified.
- **A longer context uses more VRAM but does not change the model weights.** The extra memory goes mainly to the KV cache, which in a standard transformer grows as:

  $$\text{KV cache size} \propto \text{context length} \times \text{layers} \times \text{KV heads} \times \text{head dimension} \times \text{bytes per value}$$

  The increase is small for E4B because most of its cached layers use a fixed-size sliding window. The 2% speed difference is within the range of measurement noise.

**Limitations:** the evaluation uses 20 simple questions and a single scorer. It is sufficient for choosing a default model for this project, but not for ranking the models in general.

Raw data is available in [`eval/results/`](eval/results/).

## M2: Minimal API

**Goal:** serve non-streaming chat completions in the OpenAI format, with strict validation and predictable errors.

### Running the API

Create the model volume and download the default model first, as described in [M1](#running-the-experiment). Then start both services:

```bash
cp .env.example .env
docker compose up -d --build --wait
curl http://127.0.0.1:8000/readyz
```

`/readyz` returns 200 once Ollama is reachable and the model is downloaded. The first chat request can take about 20 seconds longer while the model loads into VRAM.

### Request fields

| Field | Accepted values | Default |
|---|---|---|
| `model` | `chat-default` | Required |
| `messages` | 1 to 50 messages with the role `system`, `user`, or `assistant`; at most 6,000 characters in total | Required |
| `stream` | `true` or `false`; see [M3](#m3-streaming) | `false` |
| `max_tokens` | 1 to 2048 | 512 |
| `temperature` | 0 to 2 | 0.7 |
| `top_p` | Greater than 0, at most 1 | 0.95 |

### Errors

Every error uses the same format:

```json
{"error": {"type": "invalid_request_error", "code": "model_not_found", "message": "The requested model does not exist.", "request_id": "req_..."}}
```

| Status | Code | Cause |
|---|---|---|
| 404 | `model_not_found` | The model alias is unknown |
| 413 | `input_too_long` | The messages exceed the character limit |
| 422 | `invalid_request` | A field is missing, unknown, or out of range |
| 502 | `backend_error` | Ollama returned an error or an unusable response |
| 503 | `backend_unavailable` | Ollama is unreachable, or `/readyz` found that the service is not ready |
| 504 | `generation_timeout` | Generation exceeded the time limit |

### Design

- **Replaceable backend.** Routers depend on the interface in [`app/backends/base.py`](app/backends/base.py), so another inference engine can be added without changing the API.
- **Separate health checks.** `/healthz` reports only whether the API process is alive, because restarting the API cannot fix a stopped Ollama. `/readyz` reports whether requests can be served.
- **Asynchronous calls.** The API waits for Ollama without blocking, so other requests are still answered during generation.
- **Private by default.** Validation errors name the invalid field but do not repeat its value, and backend error details are logged rather than returned.

### Development

The tests simulate Ollama, so they need neither a GPU nor Docker.

```bash
uv sync
uv run pytest
uv run ruff check . && uv run ruff format --check .
```

## M3: Streaming

**Goal:** deliver the reply piece by piece as it is generated, and stop using the GPU when the client leaves.

### Usage

Set `stream` to `true`. The `-N` option stops curl from buffering the output:

```bash
curl -N http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "chat-default", "stream": true, "messages": [{"role": "user", "content": "What is ACID?"}]}'
```

The OpenAI Python SDK works by changing `base_url`. The SDK requires a key, but the API ignores it until M4:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="unused")
stream = client.chat.completions.create(
    model="chat-default",
    messages=[{"role": "user", "content": "What is ACID?"}],
    stream=True,
)
for chunk in stream:
    print(chunk.choices[0].delta.content or "", end="", flush=True)
```

### Response format

The response uses Server-Sent Events (SSE). Each event is one `data:` line followed by a blank line, and `[DONE]` marks a complete reply:

```text
data: {"id":"chatcmpl-...","object":"chat.completion.chunk",...,"choices":[{"index":0,"delta":{"content":"ACID"},"finish_reason":null}]}

data: {"id":"chatcmpl-...","object":"chat.completion.chunk",...,"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}

data: [DONE]
```

### Design

- **Format conversion.** Ollama streams one JSON object per line (NDJSON). [`app/backends/ollama.py`](app/backends/ollama.py) parses it, and [`app/streaming.py`](app/streaming.py) formats the pieces as SSE.
- **Errors before the first piece** still have a proper HTTP status, because the API waits for the first piece before sending status 200.
- **Errors after the first piece** are sent as a `data: {"error": ...}` event, since the status can no longer change. The stream then ends without `[DONE]`.
- **Time limit.** `GENERATION_TIMEOUT_S` limits the whole request, including model loading. The default is 120 seconds.
- **Cancellation.** When the client disconnects, the API closes its connection to Ollama, which stops generating. In a test on the GTX 1080 Ti, GPU utilization fell from about 90% to 0% within about one second.

**Limitations:** a disconnect is detected only after the first piece has been generated. Non-streaming requests are not cancelled on disconnect; they run until they finish or reach the time limit.
