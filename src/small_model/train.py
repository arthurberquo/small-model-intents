"""Train LoRA adapters on the intents and save the merged model.

uv run python -m small_model.train
"""

import argparse
import json
import math
import time

import numpy as np
import torch
from peft import LoraConfig, get_peft_model
from peft.tuners.lora import LoraLayer
from torch.nn.utils.rnn import pad_sequence

from small_model.data import ROOT, Example, answer, load
from small_model.lora import IGNORED, mask_prompt, merged_weight
from small_model.model import load_base, load_tokenizer

OUTPUT = ROOT / ".cache" / "merged"
LOSS_LOG = ROOT / "evaluation" / "results" / "loss.jsonl"
RANK, ALPHA = 16, 32
TRAIN_PER_INTENT, EPOCHS, BATCH, LEARNING_RATE = 30, 4, 32, 2e-3


def encode(example: Example, tokenizer) -> tuple[torch.Tensor, torch.Tensor]:
    prompt = tokenizer(example.prompt)["input_ids"]
    ids = [*prompt, *tokenizer(answer(example.intent))["input_ids"], tokenizer.eos_token_id]
    return torch.tensor(ids), torch.tensor(mask_prompt(ids, len(prompt)))


def merge_adapters(model) -> torch.nn.Module:
    """Write every adapter into its layer and return the plain base model."""
    for module in model.modules():
        if isinstance(module, LoraLayer):
            layer = module.get_base_layer()
            layer.weight.data = merged_weight(
                layer.weight.data,
                module.lora_A["default"].weight.data,
                module.lora_B["default"].weight.data,
                RANK,
                ALPHA,
            )
    return model.unload()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-steps", type=int, help="stop early, to check that it runs")
    limit = parser.parse_args().max_steps
    torch.manual_seed(0)
    tokenizer, model = load_tokenizer(), load_base()
    config = LoraConfig(
        r=RANK,
        lora_alpha=ALPHA,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, config)
    trained, total = model.get_nb_trainable_parameters()
    print(f"training {trained:,} of {total:,} parameters ({trained / total:.1%})")

    data = [encode(e, tokenizer) for e in load("train", TRAIN_PER_INTENT)]
    steps = EPOCHS * math.ceil(len(data) / BATCH)
    steps = min(steps, limit) if limit else steps
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=LEARNING_RATE)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, LEARNING_RATE, total_steps=steps + 1)
    rng = np.random.default_rng(0)
    LOSS_LOG.parent.mkdir(exist_ok=True)

    started, step = time.perf_counter(), 0
    model.train()
    with LOSS_LOG.open("w") as log:
        while step < steps:
            order = rng.permutation(len(data))
            for at in range(0, len(order), BATCH):
                if step == steps:
                    break
                ids, labels = zip(*(data[i] for i in order[at : at + BATCH]), strict=True)
                ids = pad_sequence(ids, batch_first=True, padding_value=tokenizer.pad_token_id)
                # Padding shares its id with the end token, so it is masked by length instead.
                mask = pad_sequence([torch.ones(len(x)) for x in labels], batch_first=True)
                labels = pad_sequence(labels, batch_first=True, padding_value=IGNORED)
                where = model.device
                loss = model(
                    input_ids=ids.to(where), attention_mask=mask.to(where), labels=labels.to(where)
                ).loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                optimizer.step()
                schedule.step()
                optimizer.zero_grad()
                step += 1
                if step % 10 == 0 or step == steps:
                    value = round(loss.item(), 4)
                    log.write(json.dumps({"step": step, "loss": value}) + "\n")
                    print(f"step {step:4}/{steps}  loss {value:.3f}", flush=True)
    print(f"trained in {time.perf_counter() - started:.0f} s")

    merged = merge_adapters(model)
    merged.save_pretrained(OUTPUT)
    print(f"merged model saved in {OUTPUT}")


if __name__ == "__main__":
    main()
