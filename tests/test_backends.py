"""Regression test: a confident "10" must not also be counted as a "1"."""
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from selfreport.backends import HFBackend, expected_score  # noqa: E402


class DigitTokenizer:
    """Splits "10" into "1" + "0", as Qwen's tokenizer does."""
    pad_token_id = 0

    def __call__(self, text, **kwargs):
        return SimpleNamespace(input_ids=torch.tensor([[ord(ch) for ch in text]]))


def always_says_ten(input_ids, attention_mask):
    logits = torch.zeros(*input_ids.shape, 128)
    after_one = input_ids == ord("1")
    logits[..., ord("1")] = torch.where(after_one, 0.0, 30.0)
    logits[..., ord("0")] = torch.where(after_one, 30.0, 0.0)
    return SimpleNamespace(logits=logits)


def test_confident_ten_scores_ten():
    b = HFBackend.__new__(HFBackend)
    b.torch, b.device, b.tok, b.model, b.chat = torch, "cpu", DigitTokenizer(), always_says_ten, True
    b._render = lambda messages: "How calm are you?"
    p = b.distribution(SimpleNamespace(messages=()))
    assert np.isclose(p.sum(), 1)
    assert expected_score(p) > 9.99  # was 5.5 before the fix
