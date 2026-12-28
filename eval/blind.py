"""Blind comparison of model answers.

Usage:
  python3 eval/blind.py generate [--models NAME ...]
  python3 eval/blind.py score      # resumable; model names stay hidden
  python3 eval/blind.py reveal     # available once every answer is scored
"""

import argparse
import json
import random
import statistics
import sys
import tomllib
from pathlib import Path

import ollama_client as ollama

HERE = Path(__file__).parent
QUESTIONS = HERE / "questions.toml"
ANSWERS = HERE / "results" / "answers.json"
SCORES = HERE / "results" / "scores.json"
MAX_TOKENS = 1024


def save(path, data):
    path.parent.mkdir(exist_ok=True)
    text = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    path.write_text(text, encoding="utf-8")


def load(path, hint):
    if not path.exists():
        sys.exit(f"{path} not found. {hint}")
    return json.loads(path.read_text(encoding="utf-8"))


def load_questions():
    if not QUESTIONS.exists():
        sys.exit(f"{QUESTIONS} not found. Copy questions.example.toml and edit it.")
    questions = tomllib.loads(QUESTIONS.read_text(encoding="utf-8")).get(
        "questions", []
    )
    if not questions:
        sys.exit(f"{QUESTIONS} contains no questions.")
    for number, question in enumerate(questions, 1):
        for field in ("id", "category", "prompt", "must_mention"):
            if not question.get(field):
                sys.exit(f"Question {number} is missing '{field}'.")
    if len({q["id"] for q in questions}) != len(questions):
        sys.exit("Question ids must be unique.")
    return questions


def generate(models, force):
    if (ANSWERS.exists() or SCORES.exists()) and not force:
        sys.exit("Results already exist. Use --force to discard answers and scores.")
    questions = load_questions()
    ollama.require_models(models)

    answers = {q["id"]: [] for q in questions}
    # Finish one model before the next to avoid reloading weights every question.
    for model in models:
        for number, question in enumerate(questions, 1):
            print(f"{model}: {number}/{len(questions)}", flush=True)
            text, _, stats = ollama.chat(
                model, question["prompt"], num_predict=MAX_TOKENS
            )
            answers[question["id"]].append(
                {
                    "model": model,
                    "text": text,
                    "truncated": stats.get("done_reason") == "length",
                }
            )
    for candidates in answers.values():
        random.shuffle(candidates)

    save(ANSWERS, [{**q, "answers": answers[q["id"]]} for q in questions])
    SCORES.unlink(missing_ok=True)
    print("Done. Do not open answers.json before scoring: it contains model names.")


def ask_score(label):
    while True:
        value = input(f"Score for {label} (1-5, q to quit): ").strip().lower()
        if value == "q":
            sys.exit("Progress saved. Run 'score' again to continue.")
        if value in {"1", "2", "3", "4", "5"}:
            return int(value)


def score():
    items = load(ANSWERS, "Run 'generate' first.")
    scores = load(SCORES, "") if SCORES.exists() else {}
    for number, item in enumerate(items, 1):
        if item["id"] in scores:
            continue
        print(f"\n{'=' * 70}\n[{number}/{len(items)}] {item['category']}")
        print(item["prompt"])
        print("\nMust mention: " + "; ".join(item["must_mention"]))
        labels = [chr(ord("A") + i) for i in range(len(item["answers"]))]
        for label, answer in zip(labels, item["answers"], strict=True):
            note = " (cut off at the token limit)" if answer["truncated"] else ""
            print(f"\n----- Answer {label}{note} -----\n{answer['text']}")
        print()
        scores[item["id"]] = [ask_score(label) for label in labels]
        save(SCORES, scores)
    print("All answers scored. Run 'reveal' to see the results.")


def reveal():
    items = load(ANSWERS, "Run 'generate' first.")
    scores = load(SCORES, "Run 'score' first.")
    remaining = sum(item["id"] not in scores for item in items)
    if remaining:
        sys.exit(f"{remaining} questions are not scored yet.")

    totals = {}
    for item in items:
        for answer, value in zip(item["answers"], scores[item["id"]], strict=True):
            by_category = totals.setdefault(answer["model"], {})
            by_category.setdefault(item["category"], []).append(value)

    categories = list(dict.fromkeys(item["category"] for item in items))
    print("| Model | " + " | ".join(categories) + " | Overall |")
    print("|---" * (len(categories) + 2) + "|")
    for model, by_category in totals.items():
        cells = [f"{statistics.mean(by_category[c]):.2f}" for c in categories]
        overall = statistics.mean(v for values in by_category.values() for v in values)
        print(f"| {model} | " + " | ".join(cells) + f" | {overall:.2f} |")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    generate_parser = commands.add_parser("generate")
    generate_parser.add_argument("--models", nargs="+", default=ollama.DEFAULT_MODELS)
    generate_parser.add_argument("--force", action="store_true")
    commands.add_parser("score")
    commands.add_parser("reveal")
    args = parser.parse_args()

    if args.command == "generate":
        generate(args.models, args.force)
    elif args.command == "score":
        score()
    else:
        reveal()


if __name__ == "__main__":
    main()
