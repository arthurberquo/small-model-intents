"""Banking77 as prompts and answers."""

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Example:
    text: str
    intent: str

    @property
    def prompt(self) -> str:
        return f"Customer: {self.text.strip()}\nTopic:"


def answer(intent: str) -> str:
    return " " + intent.replace("_", " ").lower().strip("? ")


def load(name: str, per_intent: int, seed: int = 0) -> list[Example]:
    """Take the same number of examples of every intent, in random order."""
    with (ROOT / "data" / f"{name}.csv").open(encoding="utf-8") as file:
        examples = [Example(row["text"], row["category"]) for row in csv.DictReader(file)]
    rng = np.random.default_rng(seed)
    kept: dict[str, int] = {}
    chosen = []
    for i in rng.permutation(len(examples)):
        example = examples[i]
        if kept.get(example.intent, 0) < per_intent:
            kept[example.intent] = kept.get(example.intent, 0) + 1
            chosen.append(example)
    return chosen
