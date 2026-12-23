"""Load the base model and score every possible answer for a prompt."""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

BASE = "HuggingFaceTB/SmolLM2-135M-Instruct"
REVISION = "12fd25f77366fa6b3b4b768ec3050bf629380bac"


def device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def load_tokenizer():
    return AutoTokenizer.from_pretrained(BASE, revision=REVISION)


def load_base():
    model = AutoModelForCausalLM.from_pretrained(BASE, revision=REVISION, dtype=torch.float32)
    return model.to(device())


@torch.no_grad()
def answer_scores(model, prompt_ids: list[int], answers: list[list[int]]) -> torch.Tensor:
    """Log probability of each answer after the prompt.

    The prompt runs once. Its cache is then shared by all answers, which is what makes
    comparing 77 answers per question affordable.
    """
    where = model.device
    cache = DynamicCache(config=model.config)
    first = model(input_ids=torch.tensor([prompt_ids], device=where), cache=cache)
    start = torch.log_softmax(first.logits[0, -1].float(), dim=-1)

    longest = max(len(a) for a in answers)
    ids = torch.tensor([a + [0] * (longest - len(a)) for a in answers], device=where)
    real = torch.tensor([[i < len(a) for i in range(longest)] for a in answers], device=where)
    scores = start[ids[:, 0]]
    if longest > 1:
        cache.batch_repeat_interleave(len(answers))
        output = model(input_ids=ids[:, :-1], cache=cache)
        steps = torch.log_softmax(output.logits.float(), dim=-1)
        chosen = steps.gather(2, ids[:, 1:, None]).squeeze(2)
        scores = scores + (chosen * real[:, 1:]).sum(dim=1)
    return scores
