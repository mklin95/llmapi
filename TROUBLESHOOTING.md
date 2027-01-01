# Troubleshooting

Run all commands from the repository root on the server, unless stated otherwise.

## Start here

If a remote client fails, start with [The bot cannot connect](#the-bot-cannot-connect). Otherwise, check the services:

```bash
docker compose ps
curl http://127.0.0.1:8000/healthz
curl http://127.0.0.1:8000/readyz
```

| Result | Go to |
|---|---|
| `docker compose up` stops with an error | [The services do not start](#the-services-do-not-start) |
| `/healthz` does not answer | [The API keeps restarting](#the-api-keeps-restarting) |
| `/healthz` returns 200, but `/readyz` returns 503 | [The model is not ready](#status-502-or-503-the-model-is-not-ready) |
| Both return 200 | The service is ready. Look up the status of the failing request below |

| Status | Code | Go to |
|---|---|---|
| 401 | `invalid_api_key` | [Status 401](#status-401-invalid_api_key) |
| 413, 422 | `input_too_long`, `invalid_request` | [Status 413 or 422](#status-413-or-422-the-request-is-rejected) |
| 429, 503 | `queue_full`, `queue_timeout` | [The service is busy](#status-429-or-503-the-service-is-busy) |
| 502, 503 | `backend_error`, `backend_unavailable` | [The model is not ready](#status-502-or-503-the-model-is-not-ready) |
| 504 | `generation_timeout` | [Replies are slow](#replies-are-slow) |

Most error responses contain a `request_id`. Use it to find the log line, whose `detail` field often names the cause:

```bash
docker compose logs api --no-log-prefix | grep req_...
```

After changing `.env`, run `docker compose up -d --wait`. `docker compose restart` does **not** reload `.env`.

## The services do not start

| Message from `docker compose up` | Fix |
|---|---|
| `external volume "ollama" not found` | Run `docker volume create ollama`, then [download the model](#status-502-or-503-the-model-is-not-ready) |
| `required variable LAN_IP is missing a value` (or `BOT_IP`) | Set both in `.env`, or remove `COMPOSE_FILE` if you do not need [LAN access](README.md#m6-lan-access) |
| `cannot assign requested address` | The address of this machine is not `LAN_IP`. Compare it with `ip -4 addr` |
| `port is already allocated` or `address already in use` | Another program or container uses the port. Find it with `docker ps` or `sudo ss -ltnp` |
| `caddy` keeps restarting, and its log mentions `invalid IP address` or `ParseAddr` | Separate the addresses in `BOT_IP` with spaces, not commas |
| `dependency failed to start` | Read `docker compose logs --tail 50` |

## The API keeps restarting

**Symptom:** `docker compose ps` shows `Restarting` for `api`. The API refuses to start with invalid settings, so that it is never left open by mistake.

```bash
docker compose logs api --no-log-prefix --tail 20
```

| Last log lines | Fix |
|---|---|
| `api_key_hashes` and `Field required` | Add `API_KEY_HASHES` to `.env` |
| `api_key_hashes` and `must be a comma-separated list of SHA-256 hashes` | The value is empty, or contains a key. Enter the 64-character hash |
| Another setting name | Compare its value in `.env` with `.env.example` |

Then run `docker compose up -d --wait`.

## Status 401: `invalid_api_key`

Print the hash of the key that the client sends, and compare it with `API_KEY_HASHES` in `.env`:

```bash
printf %s "$LLM_API_KEY" | sha256sum
```

- If `LLM_API_KEY` is empty or still the placeholder `sk-...`, set the real key. It applies to the current terminal only.
- If the hashes differ, create a new pair with `uv run python -m app.auth`. Put the **hash** in `.env`, give the **key** to the client, and run `docker compose up -d --wait`. A lost key cannot be recovered from its hash.

## Status 413 or 422: the request is rejected

The `message` of the error names the problem.

| Status | Cause | Fix |
|---|---|---|
| 413 `input_too_long` | The messages exceed `MAX_INPUT_CHARS` in total, or the model's context. Rare characters can take several tokens each | Send less text, for example by dropping the oldest messages |
| 413 `gateway_error` | The request body exceeds the gateway's limit of 1 MB | Send less text |
| 422 `invalid_request` | A field is unknown, missing, or out of range; see [Request fields](README.md#request-fields) | Correct the field. Some SDK options, such as `tools`, are not supported |
| 422 with `contains invalid Unicode` | The client cut an emoji in half | Split text by characters, not by bytes or UTF-16 units |

## Status 429 or 503: the service is busy

With the default settings, one request generates and three wait. This is expected protection, not a fault. To see the current load:

```bash
curl -s http://127.0.0.1:8000/metrics | grep -E '^llmapi_(active|queued)'
```

- For 429, retry after the number of seconds in the `Retry-After` header.
- Reduce `max_tokens`, so that each request finishes sooner.
- Raise `MAX_QUEUE` only together with `QUEUE_TIMEOUT_S`, and only if clients can accept a longer wait. It does not make generation faster.

## Status 502 or 503: the model is not ready

Compare the `message` in the `/readyz` response:

| Message | Cause | Fix |
|---|---|---|
| `The model backend is unavailable.` | Ollama is stopped or failing; see `detail` in the API log | Run `docker compose up -d --wait`. If it fails, read `docker compose logs ollama --tail 50` |
| `The model is not downloaded.` | The model in `MODEL_CHAT_DEFAULT` is missing | Correct the name in `.env`, or download the model |

```bash
docker compose exec ollama ollama list
docker compose exec ollama ollama pull gemma4:e4b-it-qat
```

## Replies are slow

Look at `queue_s`, `first_token_s`, and `tokens_per_s` in the request log, and at where the model runs. The reference speed on a GTX 1080 Ti is about 63 tokens/s.

```bash
docker compose logs api --no-log-prefix | grep tokens_per_s | tail -5
docker compose exec ollama ollama ps
docker compose exec ollama nvidia-smi
```

| Observation | Cause | Fix |
|---|---|---|
| High `queue_s` | Other requests are ahead in the queue | See [The service is busy](#status-429-or-503-the-service-is-busy) |
| High `first_token_s` on the first request only | The model is being loaded into VRAM, which it leaves after 30 idle minutes | Wait, or raise `OLLAMA_KEEP_ALIVE` in `compose.yaml` |
| Low `tokens_per_s`, and `PROCESSOR` is not `100% GPU` | The model does not fit in the free VRAM | Close other GPU programs, then run `docker compose restart ollama` |
| `nvidia-smi` fails | The container cannot access the GPU | Run `nvidia-smi` on the host. If it fails there too, repair the driver; otherwise check the NVIDIA Container Toolkit |
| Status 504 at normal speed | The reply is too long for `GENERATION_TIMEOUT_S` | Reduce `max_tokens` |

An empty `ollama ps` list is normal when the service is idle.

## The bot cannot connect

This applies to the gateway described in [M6](README.md#m6-lan-access). Run this on the **bot host**:

```bash
# Linux
curl --cacert llmapi-ca.crt https://<LAN_IP>:8443/v1/models -H "api-key: $LLM_API_KEY"
```

```powershell
# Windows PowerShell. A private CA has no revocation server, hence --ssl-no-revoke.
curl.exe --ssl-no-revoke --cacert llmapi-ca.crt https://<LAN_IP>:8443/v1/models -H "api-key: $env:LLM_API_KEY"
```

| Result | Cause | Fix |
|---|---|---|
| `chat-default` is listed | The connection works | Check the base URL (`https://<LAN_IP>:8443/v1`), key, and CA file in the bot, then restart it |
| 403 `ip_not_allowed` | The bot host connects from an address that is not in `BOT_IP` | [Find the right address](#find-the-address-of-the-bot-host) |
| 401 `invalid_api_key` | The key is wrong | See [Status 401](#status-401-invalid_api_key) |
| 404 `not_found` | The path does not start with `/v1/` | Correct the base URL |
| 502 `gateway_error` | The API is not running | See [Start here](#start-here) |
| Certificate error | The CA certificate is missing or outdated | [Export it again](README.md#setup) and copy it to the bot host |
| Connection refused | The gateway is not running, or the address of this machine has changed | Compare `ip -4 addr` with `LAN_IP`. If `docker compose ps` does not list `caddy`, set `COMPOSE_FILE` in `.env` |
| Timeout | A firewall or router blocks the connection | Ask the network administrator to allow TCP port 8443 from the bot host |

The gateway does not log rejected requests, and they never reach the API log.

### Find the address of the bot host

A host with several network adapters has several addresses. On the bot host, print the one that it uses to reach the gateway:

```bash
# Linux: the address after "src"
ip route get <LAN_IP>
```

```powershell
# Windows PowerShell
(Find-NetRoute -RemoteIPAddress <LAN_IP>)[0].IPAddress
```

On the server, watch the connections while the bot host retries:

```bash
sudo tcpdump -ni any tcp port 8443
```

| Addresses | Meaning |
|---|---|
| Both are the same | Add this address to `BOT_IP`, separated from others by a space, and run `docker compose up -d --wait` |
| They differ | A router translates addresses (NAT). Other hosts may share the address that the server sees, so do not use it without asking the network administrator |
| `tcpdump` shows nothing | The connection does not reach the server; see "Timeout" above |
