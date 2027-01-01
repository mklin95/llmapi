# llmapi

A self-hosted, OpenAI-compatible chat API that serves a local Large Language Model (LLM) from a single consumer GPU.

[![CI](https://github.com/mklin95/llmapi/actions/workflows/ci.yml/badge.svg)](https://github.com/mklin95/llmapi/actions/workflows/ci.yml)

llmapi puts a FastAPI gateway in front of [Ollama](https://ollama.com). Ollama runs the model; the gateway adds:

- Chat completions, streaming and non-streaming, in a subset of the OpenAI API
- API keys, stored only as hashes
- A bounded queue that rejects excess load with a clear error
- Health checks, JSON logs, and Prometheus metrics
- Optional HTTPS access for selected machines on the local network

The project is complete and also serves as a learning exercise. RAG, user accounts, billing, multiple GPUs, fine-tuning, and image or audio input are out of scope.

## Quick start

Prerequisites: Git, Docker Compose, [`uv`](https://docs.astral.sh/uv/), and an NVIDIA GPU with the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).

1. Get the code and create an API key. The key is shown only once, together with its hash.

   ```bash
   git clone https://github.com/mklin95/llmapi.git
   cd llmapi
   cp .env.example .env
   uv run python -m app.auth
   ```

2. Set `API_KEY_HASHES` in `.env` to the **hash**, and export the **key** for the client:

   ```bash
   export LLM_API_KEY="sk-..."
   ```

3. Start the services and download the model:

   ```bash
   docker volume create ollama
   docker compose up -d --build --wait
   docker compose exec ollama ollama pull gemma4:e4b-it-qat
   ```

4. Send a request. The first one takes longer because the model is loaded into VRAM.

   ```bash
   curl http://127.0.0.1:8000/v1/chat/completions \
     -H "Authorization: Bearer $LLM_API_KEY" \
     -H "Content-Type: application/json" \
     -d '{"model": "chat-default", "messages": [{"role": "user", "content": "What is ACID?"}]}'
   ```

If something fails, see [Troubleshooting](TROUBLESHOOTING.md).

## Architecture

```text
Client (curl / OpenAI SDK / web)
   |  HTTP + API key, 127.0.0.1:8000
   v
+-- Docker Compose -------------------------------+
|  api (FastAPI)                                  |
|    authenticate -> validate -> queue -> stream  |
|      |  internal network only                   |
|      v                                          |
|  ollama (GPU) -- volume: model files            |
+-------------------------------------------------+
```

Ollama has no API key authentication and exposes model management, so it is never published. The API is published on `127.0.0.1` only; use the [gateway](#m6-lan-access) for access from another machine.

**Stack:** Python 3.13, FastAPI, Pydantic v2, httpx, Ollama, Docker Compose, and Caddy; tested with pytest, respx, ruff, and GitHub Actions.

**Target environment:** Ubuntu 26.04 and a GTX 1080 Ti (11 GB) with driver 580 and CUDA 12. Pascal GPUs are not supported by CUDA 13.

## API

| Endpoint | Key | Purpose |
|---|---|---|
| `POST /v1/chat/completions` | Yes | Create a chat completion |
| `GET /v1/models` | Yes | List available models |
| `GET /healthz` | No | Check that the API process is alive |
| `GET /readyz` | No | Check that Ollama is reachable and the model is downloaded |
| `GET /metrics` | No | Report [metrics](#metrics) |

Send the key as `Authorization: Bearer <key>` or, as in Azure OpenAI, `api-key: <key>`. If both are present, only `api-key` is checked.

### Request fields

| Field | Accepted values | Default |
|---|---|---|
| `model` | `chat-default`, an alias for the configured model | Required |
| `messages` | 1 to 50 messages with the role `system`, `user`, or `assistant`; at most 6,000 characters in total | Required |
| `stream` | `true` or `false` | `false` |
| `max_tokens` | 1 to 2048 | 512 |
| `temperature` | 0 to 2 | 0.7 |
| `top_p` | Greater than 0, at most 1 | 0.95 |

Other fields are rejected with status 422.

### Streaming

With `"stream": true`, the reply arrives as Server-Sent Events in the OpenAI format and ends with `data: [DONE]`. If generation fails after the first event, the stream contains a `data: {"error": ...}` event instead of `[DONE]`. With curl, add `-N` to turn off buffering.

The OpenAI SDK needs only a different `base_url` and key:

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

### Errors

```json
{"error": {"type": "invalid_request_error", "code": "model_not_found", "message": "The requested model does not exist.", "request_id": "req_..."}}
```

| Status | Code | Cause |
|---|---|---|
| 401 | `invalid_api_key` | The API key is missing or wrong |
| 404 | `model_not_found` | The model alias is unknown |
| 413 | `input_too_long` | The messages exceed the character limit or the model's context |
| 422 | `invalid_request` | A field is missing, unknown, or invalid |
| 429 | `queue_full` | The queue is full; retry after the `Retry-After` delay |
| 502 | `backend_error` | Ollama returned an error or an unusable response |
| 503 | `backend_unavailable` | Ollama is unreachable, or the model is not downloaded (`/readyz`) |
| 503 | `queue_timeout` | The request waited too long in the queue |
| 504 | `generation_timeout` | Generation exceeded the time limit |

## Roadmap

- [x] **[M1: Inference baseline](#m1-inference-baseline).** Benchmark candidate models and select one
- [x] **[M2: Minimal API](#m2-minimal-api).** Completions, health checks, error format, and tests
- [x] **[M3: Streaming](#m3-streaming).** SSE output, cancellation, and timeouts
- [x] **[M4: Protection](#m4-protection).** API keys, queueing, and logs
- [x] **[M5: Deployment and operations](#m5-deployment-and-operations).** Small image, CI, metrics, and [troubleshooting](TROUBLESHOOTING.md)
- [x] **[M6: LAN access](#m6-lan-access).** HTTPS gateway for selected client IP addresses

## M1: Inference baseline

**Result:** `gemma4:e4b-it-qat` is the default model. Its quality is close to that of the 12B model, at about twice the speed and roughly half the VRAM.

| Model | Tokens/s | First token (s) | VRAM (MiB) | Quality (1 to 5) |
|---|---|---|---|---|
| **`gemma4:e4b-it-qat`** | **63.0** | **0.21** | **4,494** | 4.20 |
| `gemma4:12b-it-qat` | 30.0 | 0.93 | 8,180 | **4.30** |
| `granite3.3:8b` | 39.7 | 0.95 | 6,400 | 3.85 |

- **Method:** speed is the median of three runs with a context of 8,192 tokens, entirely on the GPU. Quality is the mean score of 20 [questions](eval/questions.toml) in Traditional Chinese about databases, programming, summarization, and Taiwan, scored blind by one person.
- **Local knowledge is weak in all three models** (2.20 to 3.20 on the Taiwan questions), so such answers need to be verified.
- **Doubling the context to 16,384 tokens** added 140 MiB of VRAM, mainly for the KV cache. The model weights and the speed did not change.
- **Limitation:** the sample is large enough to choose a default model, but not to rank the models in general.

To repeat the experiment (about 18 GB of downloads):

```bash
docker compose -f compose.yaml -f compose.dev.yaml up -d --wait
docker compose exec ollama ollama pull gemma4:12b-it-qat
docker compose exec ollama ollama pull granite3.3:8b
python3 eval/benchmark.py
python3 eval/blind.py generate --force   # Discards the recorded answers and scores
python3 eval/blind.py score              # Can be stopped and resumed
python3 eval/blind.py reveal
```

The recorded data is in [`eval/results/`](eval/results/).

## M2: Minimal API

- **Replaceable backend.** Routers depend on the interface in [`app/backends/base.py`](app/backends/base.py), so the inference engine can change without affecting clients.
- **Separate health checks.** `/healthz` ignores Ollama, because restarting the API cannot fix it. `/readyz` reports whether requests can be served.
- **Private errors.** Responses name the invalid field but not its value. Backend details are logged, not returned.

The tests simulate Ollama, so they need neither a GPU nor Docker:

```bash
uv run pytest
uv run ruff check . && uv run ruff format --check .
```

## M3: Streaming

- **Errors before the first text** keep their proper HTTP status, because the API sends status 200 only when the first piece arrives.
- **Disconnected clients** stop generation. In a test, GPU utilization fell from about 90% to 0% within about one second.
- **`GENERATION_TIMEOUT_S`** (default 120) limits the generation time, including model loading.

## M4: Protection

### API keys

`uv run python -m app.auth` creates a key and its hash. Give the key to the client, and add the hash to `API_KEY_HASHES` in `.env`, separated by commas. To revoke a key, remove its hash. Apply either change with:

```bash
docker compose up -d --wait
```

The API refuses to start without a valid hash. SHA-256 is sufficient because the keys are long and random.

### Queueing

| Setting | Default | Meaning |
|---|---|---|
| `MAX_CONCURRENCY` | 1 | Requests generating at the same time; must match `OLLAMA_NUM_PARALLEL` |
| `MAX_QUEUE` | 3 | Requests allowed to wait, served in order |
| `QUEUE_TIMEOUT_S` | 60 | Longest wait before status 503 |

With five simultaneous requests for 300 tokens each, four finished after 4.3, 8.7, 13.0, and 17.4 seconds, and the fifth was rejected at once with status 429.

A request holds its slot until generation ends, not when the handler returns. Clients that disconnect or stop reading lose their place.

**Limitation:** the queue is kept in process memory, so the API must run with a single worker.

### Logging

Each request produces one JSON line with its status, queue time, time to first token, token counts, and speed. Keys and message content are never logged. Use the `request_id` of an error response to find its log line:

```bash
docker compose logs api --no-log-prefix | grep req_...
```

## M5: Deployment and operations

- **Image:** the [`Dockerfile`](Dockerfile) installs the locked dependencies in one stage and copies only the result to the final image, which runs as `nobody`.
- **CI:** [GitHub Actions](.github/workflows/ci.yml) runs the lint checks and tests, validates the Compose files and the gateway configuration, and builds and starts the image. It has no GPU, so it cannot detect problems with the real model, driver, or VRAM.
- **Restarts:** the services start again after a crash or reboot if Docker starts at boot (`systemctl is-enabled docker`).

### Metrics

`curl http://127.0.0.1:8000/metrics` returns counts and timings in the Prometheus format. They contain no keys or message content, and reset when the API restarts.

| Metric | Type | Meaning |
|---|---|---|
| `llmapi_requests_total` | Counter | Finished requests by route, status, and error code |
| `llmapi_tokens_total` | Counter | Prompt and completion tokens |
| `llmapi_active_generations` | Gauge | Requests holding a generation slot |
| `llmapi_queued_requests` | Gauge | Requests waiting for a slot |
| `llmapi_queue_seconds` | Histogram | Waiting time before getting a slot |
| `llmapi_first_token_seconds` | Histogram | Time from getting a slot to the first text |
| `llmapi_chat_duration_seconds` | Histogram | Total time of successful chat requests |
| `llmapi_generation_tokens_per_second` | Histogram | Generation speed |

## M6: LAN access

An optional Caddy gateway lets selected machines use the API, for example to run a Discord bot:

```text
Bot host --HTTPS + API key--> LAN_IP:8443 (Caddy) --> api --> ollama
Other hosts ----------------> 403
```

### Setup

All machines need fixed IP addresses, for example through DHCP reservations.

1. Create a separate key for the bot with `uv run python -m app.auth`, and edit `.env`:

   ```bash
   API_KEY_HASHES=<existing hash>,<bot hash>
   LAN_IP=<address of this machine>
   BOT_IP=<address that the bot host uses to reach this machine>
   COMPOSE_FILE=compose.yaml:compose.lan.yaml
   ```

   To admit several hosts, such as one for development and one for production, separate the addresses in `BOT_IP` with **spaces** (`BOT_IP=192.0.2.10 192.0.2.11`), and create a key for each host.

   If the bot host has several network adapters, [find the right address](TROUBLESHOOTING.md#the-bot-cannot-connect) first.

2. Start the services and export the certificate of the private certificate authority (CA). It is public; the API key is the secret.

   ```bash
   docker compose up -d --build --wait
   docker compose cp caddy:/data/caddy/pki/authorities/local/root.crt llmapi-ca.crt
   ```

3. Copy `llmapi-ca.crt` to the bot host and test from there. Any machine that is not in `BOT_IP` must get status 403.

   ```bash
   # Linux
   curl --cacert llmapi-ca.crt https://<LAN_IP>:8443/v1/models -H "api-key: $LLM_API_KEY"
   ```

   ```powershell
   # Windows PowerShell
   curl.exe --ssl-no-revoke --cacert llmapi-ca.crt https://<LAN_IP>:8443/v1/models -H "api-key: $env:LLM_API_KEY"
   ```

### Python client

Pass the CA certificate to this client only. `SSL_CERT_FILE` would replace the trusted certificates of the whole program and break its other connections, such as the one to Discord.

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
```

A bot should also handle status 429 and split replies longer than Discord's limit of 2,000 characters.

### Security

- The gateway does not start unless `LAN_IP` and `BOT_IP` are set.
- The IP check uses the address of the connection, not headers such as `X-Forwarded-For`, which a client could forge. It does not replace the key, because addresses can be taken over or shared through NAT.
- Only `/v1` is forwarded, with request bodies up to 1 MB. The gateway log contains no keys.

### Limitations

- Other machines can see that port 8443 is open. Ports published by Docker bypass `ufw`.
- Errors created by the gateway (`ip_not_allowed`, `not_found`, `gateway_error`) have no `request_id`.
- Azure URLs (`/openai/deployments/...`) and expiring tokens are not supported.
- Deleting the `caddy_data` volume creates a new CA, whose certificate must be exported again.
