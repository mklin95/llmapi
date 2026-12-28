"""Minimal Ollama client for the evaluation scripts (standard library only)."""

import json
import os
import sys
import time
import urllib.error
import urllib.request

BASE_URL = os.environ.get("OLLAMA_EVAL_URL", "http://127.0.0.1:11434")
DEFAULT_MODELS = ["gemma4:e4b-it-qat", "gemma4:12b-it-qat", "granite3.3:8b"]
NUM_CTX = 8192


def _open(path, payload=None, timeout=600):
    data = None if payload is None else json.dumps(payload).encode()
    request = urllib.request.Request(
        BASE_URL + path, data=data, headers={"Content-Type": "application/json"}
    )
    try:
        return urllib.request.urlopen(request, timeout=timeout)
    except urllib.error.HTTPError as exc:
        sys.exit(f"Ollama returned HTTP {exc.code}: {exc.read().decode()}")
    except urllib.error.URLError as exc:
        sys.exit(f"Cannot reach Ollama at {BASE_URL}: {exc.reason}")


def get_json(path):
    with _open(path) as response:
        return json.load(response)


def require_models(models):
    """Exit with pull instructions if any model has not been downloaded."""
    installed = {m["name"] for m in get_json("/api/tags")["models"]}
    missing = [m for m in models if m not in installed]
    if missing:
        commands = "\n".join(
            f"  docker compose exec ollama ollama pull {m}" for m in missing
        )
        sys.exit(f"Models not downloaded. Run:\n{commands}")


def unload(model):
    with _open("/api/generate", {"model": model, "keep_alive": 0}) as response:
        response.read()


def chat(model, prompt, *, num_predict, num_ctx=NUM_CTX, temperature=0):
    """Stream one reply. Return its text, time to first token, and final stats."""
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": True,
        "think": False,
        "options": {
            "num_ctx": num_ctx,
            "num_predict": num_predict,
            "temperature": temperature,
            "seed": 42,
        },
    }
    parts, first_token_s, final = [], None, None
    start = time.perf_counter()
    with _open("/api/chat", payload) as response:
        for line in response:
            chunk = json.loads(line)
            if "error" in chunk:
                sys.exit(f"{model} failed: {chunk['error']}")
            text = chunk.get("message", {}).get("content", "")
            if text:
                if first_token_s is None:
                    first_token_s = time.perf_counter() - start
                parts.append(text)
            if chunk.get("done"):
                final = chunk
    if final is None or first_token_s is None:
        sys.exit(f"{model} returned an empty or incomplete response")
    return "".join(parts), first_token_s, final
