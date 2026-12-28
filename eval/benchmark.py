"""Measure generation speed, time to first token, and VRAM for each model.

Usage: python3 eval/benchmark.py [--models NAME ...] [--num-ctx N]
"""

import argparse
import json
import statistics
import subprocess
import time
from datetime import datetime
from pathlib import Path

import ollama_client as ollama

RESULTS = Path(__file__).parent / "results"
PASSAGE = (
    "資料庫交易是一組必須全部成功或全部失敗的操作。以銀行轉帳為例，系統要先從甲帳戶"
    "扣款，再把款項存入乙帳戶。如果扣款之後系統當機，沒有交易機制的資料庫就會讓錢"
    "憑空消失。因此資料庫會先把變更寫入日誌，重新啟動時再依日誌復原或重做。"
)


def gpu_memory_mib():
    output = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        text=True,
    )
    return int(output.splitlines()[0])


def measure(model, runs, num_ctx):
    # Start from an empty GPU so the memory difference belongs to this model.
    for loaded in ollama.get_json("/api/ps")["models"]:
        ollama.unload(loaded["name"])
    deadline = time.monotonic() + 30
    while ollama.get_json("/api/ps")["models"] and time.monotonic() < deadline:
        time.sleep(0.5)
    time.sleep(2)
    baseline = gpu_memory_mib()

    _, _, warmup = ollama.chat(model, "你好", num_predict=8, num_ctx=num_ctx)

    speeds, first_tokens, prompt_tokens = [], [], []
    for run in range(runs):
        # A unique first line prevents Ollama from reusing the cached prompt.
        prompt = (
            f"測試編號{time.time_ns()}\n{PASSAGE * 4}\n"
            "請根據上文，詳細說明交易的ACID特性，每項至少舉兩個例子。"
        )
        _, first_token_s, stats = ollama.chat(
            model, prompt, num_predict=512, num_ctx=num_ctx
        )
        speed = stats["eval_count"] / (stats["eval_duration"] / 1e9)
        speeds.append(speed)
        first_tokens.append(first_token_s)
        prompt_tokens.append(stats["prompt_eval_count"])
        print(
            f"  run {run + 1}: {speed:.1f} tokens/s, first token {first_token_s:.2f} s"
        )

    loaded = next(m for m in ollama.get_json("/api/ps")["models"] if m["name"] == model)
    return {
        "model": model,
        "num_ctx": num_ctx,
        "tokens_per_s": round(statistics.median(speeds), 1),
        "first_token_s": round(statistics.median(first_tokens), 2),
        "prompt_tokens": round(statistics.median(prompt_tokens)),
        "load_s": round(warmup["load_duration"] / 1e9, 1),
        "gpu_percent": round(100 * loaded["size_vram"] / loaded["size"]),
        "vram_mib": gpu_memory_mib() - baseline,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=ollama.DEFAULT_MODELS)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--num-ctx", type=int, default=ollama.NUM_CTX)
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be at least 1")
    ollama.require_models(args.models)

    rows = []
    for model in args.models:
        print(model)
        rows.append(measure(model, args.runs, args.num_ctx))

    print("\n| Model | Context | Tokens/s | First token (s) | GPU | VRAM (MiB) |")
    print("|---|---|---|---|---|---|")
    for r in rows:
        print(
            f"| {r['model']} | {r['num_ctx']} | {r['tokens_per_s']} "
            f"| {r['first_token_s']} | {r['gpu_percent']}% | {r['vram_mib']} |"
        )

    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / f"benchmark-{datetime.now():%Y%m%d-%H%M%S}.json"
    path.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved {path}")


if __name__ == "__main__":
    main()
