# Troubleshooting

Run all commands from the repository root.

## Start here

```bash
docker compose ps
curl -i http://127.0.0.1:8000/healthz
curl -i http://127.0.0.1:8000/readyz
```

| `/healthz` | `/readyz` | Meaning | Go to |
|---|---|---|---|
| No connection | No connection | The API is not running | [The API keeps restarting](#the-api-keeps-restarting) |
| 200 | 503 | The API works, but Ollama or the model is not ready | [Status 503 or 502](#status-503-or-502-the-model-is-not-ready) |
| 200 | 200 | The service is ready; check the status of the failing request | [401](#status-401-invalid_api_key), [429](#status-429-queue_full), [slow replies](#replies-are-slow) |

Every error response contains a `request_id`. Use it to find the matching log line, whose `detail` field often names the cause:

```bash
docker compose logs api --no-log-prefix | grep req_...
```

After changing `.env`, run `docker compose up -d --wait`. `docker compose restart` does **not** reload `.env`.

## Status 401: `invalid_api_key`

**Symptom:** requests to `/v1` return 401, while `/healthz` returns 200.

**Check:** print the hash of the key that the client sends, and compare it with `API_KEY_HASHES` in `.env`:

```bash
printf %s "$LLM_API_KEY" | sha256sum
```

**Fix:**

- If `LLM_API_KEY` is empty or still the placeholder `sk-...`, export the real key. `export` applies to the current terminal only.
- If the hashes differ, create a new pair with `uv run python -m app.auth`. Put the **hash** in `.env`, give the **key** to the client, and run `docker compose up -d --wait`. A lost key cannot be recovered from its hash.

## Status 503 or 502: the model is not ready

**Symptom:** `/readyz` returns 503, and chat requests return 503 or 502.

**Check:** compare the `message` in the `/readyz` response.

| Message | Cause | Fix |
|---|---|---|
| `The model backend is unavailable.` | Ollama is stopped, unreachable, or failing; see `detail` in the API log | `docker compose up -d --wait`; if it fails, read `docker compose logs ollama --tail 50` |
| `The model is not downloaded.` | The model in `MODEL_CHAT_DEFAULT` is missing. Chat requests return 502 with `HTTP 404 from /api/chat` in the log | Correct the name in `.env`, or download the model as shown below |

```bash
docker compose exec ollama ollama list
docker compose exec ollama ollama pull gemma4:e4b-it-qat
```

A chat request can also return 503 with the code `queue_timeout`. In that case the service is overloaded; see the next section.

## Status 429: `queue_full`

**Symptom:** some requests fail at once with 429 while others succeed.

**Check:** see how many requests are generating and waiting:

```bash
curl -s http://127.0.0.1:8000/metrics | grep -E '^llmapi_(active|queued)'
```

With the default settings, 1 active and 3 queued requests mean that the service is full. This is expected protection, not a fault.

**Fix:**

- Retry after the number of seconds in the `Retry-After` header.
- Reduce `max_tokens` so that each request finishes sooner.
- Raise `MAX_QUEUE` only if clients can accept a longer wait. It does not make generation faster.

## Replies are slow

**Symptom:** replies succeed but take much longer than usual.

**Check:** look at `queue_s`, `first_token_s`, and `tokens_per_s` in the request log, and at where the model runs:

```bash
docker compose logs api --no-log-prefix | grep tokens_per_s | tail -5
docker compose exec ollama ollama ps
docker compose exec ollama nvidia-smi
```

| Observation | Cause | Fix |
|---|---|---|
| High `queue_s` | Other requests are ahead in the queue | See [429](#status-429-queue_full) |
| High `first_token_s` on the first request only | The model is being loaded into VRAM, which it leaves after 30 idle minutes | Wait, or raise `OLLAMA_KEEP_ALIVE` in `compose.yaml` |
| Low `tokens_per_s`, and `PROCESSOR` is not `100% GPU` | The model does not fit in the free VRAM, so part of it runs on the CPU | Close other GPU programs, or reduce `NUM_CTX`; then run `docker compose restart ollama` |
| `nvidia-smi` fails | The container cannot access the GPU | Run `nvidia-smi` on the host. If it fails there too, repair the driver; otherwise check the NVIDIA Container Toolkit |

The reference speed on a GTX 1080 Ti is about 63 tokens/s. An empty `ollama ps` list is normal when the service is idle.

## The API keeps restarting

**Symptom:** `docker compose ps` shows `Restarting` for `api`, and port 8000 refuses connections.

**Check:**

```bash
docker compose logs api --no-log-prefix --tail 20
```

| Last log lines | Cause | Fix |
|---|---|---|
| `api_key_hashes` and `Field required` | `API_KEY_HASHES` is not set | Add it to `.env` |
| `api_key_hashes` and `must be a comma-separated list of SHA-256 hashes` | The value is empty, or a key was entered instead of its hash | Enter the 64-character hash |
| Another setting name | That value in `.env` is invalid | Compare it with `.env.example` |

Then run `docker compose up -d --wait`. The API refuses to start without a valid hash so that it is never left open by mistake.

## The bot cannot connect

This applies to the gateway described in [M6](README.md#m6-lan-access). First run the test on the bot host:

```bash
curl --cacert llmapi-ca.crt https://<LAN_IP>:8443/v1/models -H "api-key: $LLM_API_KEY"
```

| Result | Cause | Fix |
|---|---|---|
| 403 `ip_not_allowed` | The address of the bot host is not `BOT_IP` | Find the address that the bot host uses, as shown below, and set `BOT_IP` to it |
| 401 `invalid_api_key` | The gateway admitted the host, but the key is wrong | See [401](#status-401-invalid_api_key) |
| 502 `gateway_error` | The API is not running | See [Start here](#start-here) |
| `unable to get local issuer certificate` | The CA certificate is missing or outdated | Export `llmapi-ca.crt` again and copy it to the bot host |
| Connection refused | The gateway is not running, or the address of this machine has changed | Compare `ip -4 addr` with `LAN_IP`, then run `docker compose up -d --wait` |
| Timeout | A network firewall blocks port 8443, or the two hosts cannot reach each other | Try `ping <LAN_IP>`, then ask the network administrator |

To find the address that the bot host uses to reach the gateway, run this on the bot host:

```bash
# Linux: the address after "src"
ip route get <LAN_IP>
```

```powershell
# Windows PowerShell
(Find-NetRoute -RemoteIPAddress <LAN_IP>)[0].IPAddress
```

On Windows, use `curl.exe` and add `--ssl-no-revoke`, because a private CA has no revocation server.

If `docker compose ps` does not list `caddy`, check that `COMPOSE_FILE` is set in `.env`.
