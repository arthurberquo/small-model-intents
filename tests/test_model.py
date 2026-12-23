import pytest
import torch
from peft import LoraConfig, get_peft_model
from transformers import LlamaConfig, LlamaForCausalLM

from small_model.data import load
from small_model.model import answer_scores
from small_model.train import ALPHA, RANK, merge_adapters


@pytest.fixture
def tiny_model():
    torch.manual_seed(0)
    config = LlamaConfig(
        vocab_size=50,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    return LlamaForCausalLM(config).eval()


def test_shared_cache_gives_the_same_scores_as_separate_runs(tiny_model):
    prompt, answers = [3, 4, 5], [[7], [8, 9, 10], [11, 12]]
    expected = []
    for answer in answers:
        with torch.no_grad():
            logits = tiny_model(input_ids=torch.tensor([prompt + answer])).logits[0]
        steps = torch.log_softmax(logits, dim=-1)[len(prompt) - 1 : -1]
        expected.append(sum(steps[i, token] for i, token in enumerate(answer)))
    assert torch.allclose(
        answer_scores(tiny_model, prompt, answers), torch.stack(expected), atol=1e-4
    )


def test_merged_model_answers_like_the_one_with_adapters(tiny_model):
    config = LoraConfig(
        r=RANK, lora_alpha=ALPHA, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM"
    )
    model = get_peft_model(tiny_model, config).eval()
    for name, parameter in model.named_parameters():
        if "lora_B" in name:
            torch.nn.init.normal_(parameter, std=0.1)
    ids = torch.tensor([[1, 2, 3, 4]])
    with torch.no_grad():
        with_adapters = model(input_ids=ids).logits
        merged = merge_adapters(model)
        assert torch.allclose(merged(input_ids=ids).logits, with_adapters, atol=1e-4)
    assert not any("lora" in name for name, _ in merged.named_parameters())


def test_training_and_test_questions_do_not_overlap():
    training = {e.text for e in load("train", 30)}
    test = [e.text for e in load("test", 8)]
    assert len(test) == 8 * 77
    assert not training & set(test)
