"""The two ideas behind this project: what the model learns from, and what LoRA adds."""

import torch

IGNORED = -100  # the label value PyTorch's cross entropy skips


def mask_prompt(input_ids: list[int], prompt_length: int) -> list[int]:
    """Return the training labels: the ids, with the prompt part replaced by IGNORED.

    Without the mask the model also spends its learning on predicting the customer's
    question, which is most of the tokens and not the task.

    - the labels have the same length as `input_ids`. Transformers shifts them by one
      position itself, so do not shift here
    - raise ValueError when nothing would be left to learn, that is, when
      `prompt_length` is negative or not smaller than len(input_ids)
    - do not change the input list
    """
    if not 0 <= prompt_length < len(input_ids):
        raise ValueError("the prompt must leave at least one token to learn")
    return [IGNORED] * prompt_length + input_ids[prompt_length:]


def merged_weight(
    weight: torch.Tensor, lora_a: torch.Tensor, lora_b: torch.Tensor, rank: int, alpha: int
) -> torch.Tensor:
    """Fold a trained adapter into the original weight, so inference needs no extra step.

    LoRA keeps `weight` (out, in) frozen and trains two thin matrices: `lora_a` (rank, in)
    and `lora_b` (out, rank). The layer then acts as W + (alpha / rank) * B A. Return that
    matrix without changing `weight`.
    """
    return weight + (alpha / rank) * (lora_b @ lora_a)
