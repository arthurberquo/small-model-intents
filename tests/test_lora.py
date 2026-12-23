import pytest
import torch

from small_model.lora import IGNORED, mask_prompt, merged_weight


def test_only_the_answer_is_learned():
    assert mask_prompt([5, 6, 7, 8], 2) == [IGNORED, IGNORED, 7, 8]


def test_input_is_not_changed():
    ids = [5, 6, 7]
    mask_prompt(ids, 1)
    assert ids == [5, 6, 7]


def test_empty_prompt_keeps_everything():
    assert mask_prompt([5, 6], 0) == [5, 6]


@pytest.mark.parametrize("length", [-1, 3, 4])
def test_nothing_left_to_learn_is_an_error(length):
    with pytest.raises(ValueError):
        mask_prompt([5, 6, 7], length)


def test_merge_matches_the_two_step_computation():
    torch.manual_seed(0)
    weight, a, b = torch.randn(6, 4), torch.randn(2, 4), torch.randn(6, 2)
    x = torch.randn(4)
    expected = weight @ x + (8 / 2) * (b @ (a @ x))
    assert torch.allclose(merged_weight(weight, a, b, rank=2, alpha=8) @ x, expected, atol=1e-5)


def test_untrained_adapter_changes_nothing():
    weight, a = torch.randn(3, 5), torch.randn(2, 5)
    original = weight.clone()
    assert torch.equal(merged_weight(weight, a, torch.zeros(3, 2), 2, 4), original)
    assert torch.equal(weight, original)
