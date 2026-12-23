"""Compare the base model, the fine-tuned one and a simple classifier on unseen questions.

uv run python -m evaluation.benchmark
"""

import json
import time
from pathlib import Path

import numpy as np
import torch
from fastembed import TextEmbedding
from sklearn.linear_model import LogisticRegression
from transformers import AutoModelForCausalLM

from small_model.data import ROOT, Example, answer, load
from small_model.model import answer_scores, device, load_base, load_tokenizer
from small_model.train import OUTPUT, TRAIN_PER_INTENT

RESULTS = Path(__file__).with_name("results") / "benchmark.json"
START, END = "<!-- benchmark:start -->", "<!-- benchmark:end -->"
TEST_PER_INTENT = 8
EMBEDDING = "BAAI/bge-small-en-v1.5"


def language_model(model, tokenizer, test: list[Example], intents: list[str]) -> dict:
    model.eval()
    answers = [tokenizer(answer(i))["input_ids"] + [tokenizer.eos_token_id] for i in intents]
    right, latencies = [], []
    for example in test:
        started = time.perf_counter()
        scores = answer_scores(model, tokenizer(example.prompt)["input_ids"], answers)
        right.append(intents[int(scores.argmax())] == example.intent)
        latencies.append(time.perf_counter() - started)
    return {"right": right, "ms": float(np.median(latencies) * 1000)}


def simple_classifier(training: list[Example], test: list[Example]) -> dict:
    embedder = TextEmbedding(EMBEDDING, cache_dir=str(ROOT / ".cache" / "models"))

    def vectors(examples: list[Example]) -> np.ndarray:
        return np.array(list(embedder.embed([e.text for e in examples])))

    model = LogisticRegression(alpha=0.1, max_iter=1000)
    model.fit(vectors(training), [e.intent for e in training])
    predicted = model.predict(vectors(test))
    latencies = []
    for example in test[:50]:
        started = time.perf_counter()
        model.predict(vectors([example]))
        latencies.append(time.perf_counter() - started)
    right = [bool(p == e.intent) for p, e in zip(predicted, test, strict=True)]
    return {"right": right, "ms": float(np.median(latencies) * 1000)}


def interval(right: list[bool]) -> tuple[float, float]:
    """95% bootstrap interval for the accuracy."""
    values = np.array(right, float)
    picks = np.random.default_rng(0).integers(0, len(values), (5000, len(values)))
    low, high = np.percentile(values[picks].mean(axis=1), [2.5, 97.5])
    return float(low), float(high)


def main() -> None:
    if not OUTPUT.exists():
        raise SystemExit("no fine-tuned model yet: run `uv run python -m small_model.train`")
    training, test = load("train", TRAIN_PER_INTENT), load("test", TEST_PER_INTENT)
    intents = sorted({e.intent for e in training})
    tokenizer = load_tokenizer()
    tuned = AutoModelForCausalLM.from_pretrained(OUTPUT, dtype=torch.float32).to(device())
    results = {
        "Base model, 135M": language_model(load_base(), tokenizer, test, intents),
        "Fine-tuned with LoRA": language_model(tuned, tokenizer, test, intents),
        "Embeddings + logistic regression": simple_classifier(training, test),
    }
    lines = ["| Model | Accuracy | 95% interval | Time per question |", "|---|---|---|---|"]
    report = {"test_questions": len(test), "models": {}}
    for name, result in results.items():
        accuracy, (low, high) = float(np.mean(result["right"])), interval(result["right"])
        report["models"][name] = {"accuracy": accuracy, "interval": [low, high], "ms": result["ms"]}
        lines.append(
            f"| {name} | {accuracy:.1%} | {low:.0%} to {high:.0%} | {result['ms']:.0f} ms |"
        )
    table = "\n".join(lines)
    RESULTS.parent.mkdir(exist_ok=True)
    RESULTS.write_text(json.dumps(report, indent=2) + "\n")
    readme = (ROOT / "README.md").read_text()
    before, rest = readme.split(START, 1)
    (ROOT / "README.md").write_text(f"{before}{START}\n{table}\n{END}{rest.split(END, 1)[1]}")
    print(table)


if __name__ == "__main__":
    main()
