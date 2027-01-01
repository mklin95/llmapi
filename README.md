# llmapi

A self-hosted, OpenAI-compatible chat API that serves a local Large Language Model (LLM) from a single consumer GPU.

[![CI](https://github.com/mklin95/llmapi/actions/workflows/ci.yml/badge.svg)](https://github.com/mklin95/llmapi/actions/workflows/ci.yml)

> **Status:** complete. All milestones in the [roadmap](#roadmap) are finished. By default the service is available on the local machine only; [M6](#m6-lan-access) opens it to a single client on the local network.

## Overview

llmapi puts a FastAPI gateway in front of [Ollama](https://ollama.com). Ollama runs the model; the gateway adds authentication, input validation, queueing, and a stable API, so the model or inference engine can change without affecting clients.

The project is also a learning exercise in GPU container deployment, asynchronous APIs, streaming, concurrency control, and service operations.

### Features

- Chat completions, streaming (SSE) and non-streaming, using a subset of the OpenAI API
- API key authentication with hashed keys
- Optional HTTPS access for one client IP address on the local network
- Bounded request queue that rejects excess load with a clear error
- Liveness and readiness checks, structured JSON logs, and basic metrics
- Deployment with Docker Compose, and CI that needs no GPU

RAG, user registration, billing, multi-GPU serving, fine-tuning, and image or audio input are out of scope for this version.

## Quick start

Prerequisites: Git, Docker Compose, an NVIDIA GPU with the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html), and [`uv`](https://docs.astral.sh/uv/).

1. Get the code and create an API key. The command prints the key once, together with its hash.

   ```bash
   git clone https://github.com/mklin95/llmapi.git
   cd llmapi
   cp .env.example .env
   uv run python -m app.auth
   ```

2. Set `API_KEY_HASHES` in `.env` to the printed **hash**, and export the **key** for the client:

   ```bash
   export LLM_API_KEY="sk-..."
   ```

3. Start the services and download the model.

   ```bash
   docker volume create ollama
   docker compose up -d --build --wait
   docker compose exec ollama ollama pull gemma4:e4b-it-qat
   ```

4. Check that the service is ready, then send the [example request](#api).

   ```bash
   curl http://127.0.0.1:8000/readyz
   ```

The first chat request can take about 20 seconds longer while the model loads into VRAM. If something fails, see [Troubleshooting](TROUBLESHOOTING.md).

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

Ollama has no built-in API key authentication and exposes model management endpoints, so it is never reachable from the network. The API binds to `127.0.0.1`; [M6](#m6-lan-access) adds an optional HTTPS gateway in front of it.

## Technology

| Area | Choice |
|---|---|
| Language | Python 3.13, managed with `uv` |
| Web framework | FastAPI, Pydantic v2 |
| HTTP client | httpx |
| HTTPS gateway (optional) | Caddy |
| Inference engine | Ollama |
| Default model | Gemma 4 E4B QAT (`gemma4:e4b-it-qat`), selected in [M1](#m1-inference-baseline) |
| Testing and quality | pytest, respx, ruff, GitHub Actions |

**Target environment:** Ubuntu 26.04, Docker Compose, and an NVIDIA GTX 1080 Ti (11 GB) with driver 580 and CUDA 12. Pascal GPUs are not supported by CUDA 13, so CUDA 13-only dependencies cannot be used.

## API

| Endpoint | Auth | Purpose |
|---|---|---|
| `POST /v1/chat/completions` | Yes | Create a chat completion |
| `GET /v1/models` | Yes | List available models |
| `GET /healthz` | No | Check that the API process is alive |
| `GET /readyz` | No | Check that Ollama is reachable and the model is downloaded |
| `GET /metrics` | No | Report [metrics](#metrics) in the Prometheus text format |

Requests to `/v1` need an API key; see [M4](#m4-protection) for how to create one. Send it as `Authorization: Bearer <key>` or, as in Azure OpenAI, `api-key: <key>`. If both are present, only `api-key` is checked.

Example request:

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Authorization: Bearer $LLM_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"model": "chat-default", "messages": [{"role": "user", "content": "What is ACID?"}]}'
```

`chat-default` is an alias that the server maps to the configured model. Unsupported request fields are rejected with status 422.

## Roadmap

- [x] **[M1: Inference baseline](#m1-inference-baseline).** Run Ollama on the GPU, benchmark candidate models, and select one
- [x] **[M2: Minimal API](#m2-minimal-api).** Non-streaming completions, health checks, error format, and tests
- [x] **[M3: Streaming](#m3-streaming).** SSE output, cancellation on client disconnect, and generation timeouts
- [x] **[M4: Protection](#m4-protection).** API keys, concurrency and queue limits, and JSON logging
- [x] **[M5: Deployment and operations](#m5-deployment-and-operations).** Multi-stage non-root image, CI, metrics, and a [troubleshooting guide](TROUBLESHOOTING.md)
- [x] **[M6: LAN access](#m6-lan-access).** HTTPS gateway that admits one client IP address, and the `api-key` header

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

Follow the [quick start](#quick-start). `/readyz` returns 200 once Ollama is reachable and the model is downloaded.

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
| 401 | `invalid_api_key` | The API key is missing or wrong |
| 404 | `model_not_found` | The model alias is unknown |
| 413 | `input_too_long` | The messages exceed the character limit |
| 422 | `invalid_request` | A field is missing, unknown, or out of range |
| 429 | `queue_full` | Too many requests are waiting; retry after the `Retry-After` delay |
| 502 | `backend_error` | Ollama returned an error or an unusable response |
| 503 | `backend_unavailable` | Ollama is unreachable, or `/readyz` found that the service is not ready |
| 503 | `queue_timeout` | The request waited too long in the queue |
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
  -H "Authorization: Bearer $LLM_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"model": "chat-default", "stream": true, "messages": [{"role": "user", "content": "What is ACID?"}]}'
```

The OpenAI Python SDK works by changing `base_url` and the API key:

```python
import os

from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key=os.environ["LLM_API_KEY"])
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

## M4: Protection

**Goal:** allow only known clients, keep waiting times predictable under load, and record what happened without storing private content.

### API keys

Create a key and its hash:

```bash
uv run python -m app.auth
```

Give the key to the client; it is shown only once. Add the hash to `API_KEY_HASHES` in `.env`, using commas to separate several hashes, then apply the change:

```bash
docker compose up -d --wait
export LLM_API_KEY="sk-..."
```

To revoke a key, remove its hash and run `docker compose up -d --wait` again. The API refuses to start without a valid hash, so it cannot be left open by mistake.

### Queueing

| Setting | Default | Meaning |
|---|---|---|
| `MAX_CONCURRENCY` | 1 | Requests generating at the same time; must match `OLLAMA_NUM_PARALLEL` |
| `MAX_QUEUE` | 3 | Requests allowed to wait |
| `QUEUE_TIMEOUT_S` | 60 | Longest wait before status 503 |

Waiting requests are served in order. When the queue is full, new requests are rejected at once with status 429, which is more useful to a client than a long wait that may end in a timeout.

Five simultaneous requests for 300 tokens each on the GTX 1080 Ti gave this result:

| Request | Status | Time (s) |
|---|---|---|
| Generated immediately | 200 | 4.3 |
| First in the queue | 200 | 8.7 |
| Second in the queue | 200 | 13.0 |
| Third in the queue | 200 | 17.4 |
| Rejected | 429 | 0.01 |

### Logging

Each request produces one JSON line:

```json
{"time": "2026-12-28T15:32:56.115+00:00", "level": "INFO", "message": "request", "request_id": "req_...", "method": "POST", "path": "/v1/chat/completions", "status": 200, "stream": false, "input_chars": 13, "queue_s": 4.335, "first_token_s": 0.044, "finish_reason": "length", "prompt_tokens": 18, "completion_tokens": 300, "tokens_per_s": 69.9, "duration_s": 8.68}
```

API keys and message content are never logged. Error responses contain the same `request_id`, so a reported error can be found in the log:

```bash
docker compose logs api --no-log-prefix | grep req_...
```

### Design

- **A slot is held until generation really ends.** For a streamed reply, that is after the last chunk, not when the request handler returns.
- **Disconnected clients free their place** while waiting, before the first token, and during generation, for both streaming and non-streaming requests.
- **Stalled clients are dropped.** A client that stops reading cannot hold the only slot beyond the generation time limit.
- **Keys are stored as SHA-256 hashes** and compared in constant time. A fast hash is sufficient because the keys are long and random.

**Limitation:** the queue is kept in process memory, so the API must run with a single worker.

## M5: Deployment and operations

**Goal:** build a small image, check every change automatically, and make the state of the service visible.

### Image

The [`Dockerfile`](Dockerfile) has two stages. The first installs the locked dependencies with `uv`; the second copies only the installed packages and the application. The container runs as the unprivileged user `nobody`.

### Continuous integration

[GitHub Actions](.github/workflows/ci.yml) runs two jobs on every push to `main` and every pull request:

| Job | Checks |
|---|---|
| `test` | Lock file, lint, formatting, and tests |
| `image` | Compose files, image build, `/healthz` in the running container, and rejection of requests without a key |

CI has no GPU and simulates Ollama, so it cannot detect problems with the real model, driver, or VRAM.

### Metrics

```bash
curl http://127.0.0.1:8000/metrics
```

| Metric | Type | Meaning |
|---|---|---|
| `llmapi_requests_total` | Counter | Finished requests by route, status, and error code |
| `llmapi_active_generations` | Gauge | Requests holding a generation slot |
| `llmapi_queued_requests` | Gauge | Requests waiting for a slot |
| `llmapi_queue_seconds` | Histogram | Waiting time before getting a slot |
| `llmapi_first_token_seconds` | Histogram | Time from getting a slot to the first text |
| `llmapi_chat_duration_seconds` | Histogram | Total time of successful chat requests |
| `llmapi_generation_tokens_per_second` | Histogram | Generation speed |
| `llmapi_tokens_total` | Counter | Prompt and completion tokens of completed replies |

Metrics contain no keys or message content. They are kept in memory and reset when the API restarts. A Prometheus server can collect them, but none is included.

### Restart behavior

All services use `restart: unless-stopped`, so Docker starts them again after a crash or reboot, provided that Docker itself starts at boot (`systemctl is-enabled docker`). Services stopped with `docker compose stop` stay stopped.

### Local use only

The API is published on `127.0.0.1` without TLS. Do not publish it on another address; use the gateway in [M6](#m6-lan-access), which adds HTTPS and does not forward `/metrics`.

## M6: LAN access

**Goal:** let one application on another machine, such as a Discord bot, use the API without opening it to the rest of the network.

```text
Bot host --HTTPS + API key--> LAN_IP:8443 (Caddy) --> api --> ollama
Other hosts ----------------> 403
```

A request must pass three checks: the source IP address, TLS, and the API key. The IP check does not replace the key, because addresses on a local network can be forged or shared.

### Setup

Both machines need fixed IP addresses, for example through DHCP reservations.

1. Create a separate key for the bot, so that it can be revoked on its own:

   ```bash
   uv run python -m app.auth
   ```

2. Edit `.env`. Add the new hash after the existing one, separated by a comma, and set the addresses:

   ```bash
   API_KEY_HASHES=<existing hash>,<bot hash>
   LAN_IP=<address of this machine>
   BOT_IP=<address of the bot host>
   COMPOSE_FILE=compose.yaml:compose.lan.yaml
   ```

3. Start the services and export the certificate of the private certificate authority (CA):

   ```bash
   docker compose up -d --build --wait
   docker compose cp caddy:/data/caddy/pki/authorities/local/root.crt llmapi-ca.crt
   ```

4. Copy `llmapi-ca.crt` to the bot host and test from there. The certificate is public; the API key is the secret.

   ```bash
   curl --cacert llmapi-ca.crt https://<LAN_IP>:8443/v1/models -H "api-key: $LLM_API_KEY"
   ```

   In Windows PowerShell:

   ```powershell
   curl.exe --ssl-no-revoke --cacert llmapi-ca.crt https://<LAN_IP>:8443/v1/models -H "api-key: $env:LLM_API_KEY"
   ```

The same command must return 403 on any other machine.

### Using it from a bot

Pass the CA certificate to this client only. Setting `SSL_CERT_FILE` instead would replace the trusted certificates of the whole program and break its connection to Discord.

```python
import os
import ssl

from openai import AsyncOpenAI, DefaultAsyncHttpxClient

llm = AsyncOpenAI(
    base_url="https://<LAN_IP>:8443/v1",
    api_key=os.environ["LLM_API_KEY"],
    http_client=DefaultAsyncHttpxClient(
        verify=ssl.create_default_context(cafile="llmapi-ca.crt")
    ),
)


async def ask(question: str) -> str:
    reply = await llm.chat.completions.create(
        model="chat-default",
        messages=[{"role": "user", "content": question}],
    )
    return reply.choices[0].message.content
```

A Discord message is limited to 2,000 characters, so longer replies must be split. The bot should also handle status 429, which means that the queue is full.

### Design

- **Closed by default.** The gateway is a separate Compose file and does not start unless `LAN_IP` and `BOT_IP` are set.
- **The IP check uses the address of the connection**, not headers such as `X-Forwarded-For`, which a client could forge.
- **Only `/v1` is forwarded.** Metrics, health checks, and API docs stay on the local machine. Request bodies are limited to 1 MB.
- **Keys stay out of the gateway log.** Caddy hides `Authorization` by default but not `api-key`, so the [`Caddyfile`](Caddyfile) removes both.

### Limitations

- Other machines can still see that port 8443 is open, although they only receive 403. Ports published by Docker bypass `ufw`, so a `ufw` rule does not hide it.
- If the bot host shares its address with others through NAT, the IP check admits all of them, and only the key keeps them out.
- Errors created by the gateway (`ip_not_allowed`, `not_found`, `gateway_error`) have no `request_id`.
- The Azure URL format (`/openai/deployments/...`) and expiring tokens are not supported.
- The private CA is stored in the `caddy_data` volume. If the volume is deleted, export the new certificate and copy it to the bot host again.
