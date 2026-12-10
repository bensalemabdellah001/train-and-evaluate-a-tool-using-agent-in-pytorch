import pytest
import torch
from model import ToolLM, VOCAB


_V = len(VOCAB)


def _small_model():
    torch.manual_seed(42)
    return ToolLM(_V, block_size=20, d_model=16, n_head=2, n_layer=1)


def test_output_shape():
    # output is (B, T, vocab_size)
    model = _small_model()
    idx = torch.randint(0, _V, (3, 10))
    out = model(idx)
    assert out.shape == (3, 10, _V)


def test_causality():
    # changing token at position t must NOT change logits at positions < t
    model = _small_model()
    model.eval()
    idx = torch.randint(0, _V, (1, 10))
    with torch.no_grad():
        logits1 = model(idx).clone()
        idx2 = idx.clone()
        idx2[0, 5] = (idx2[0, 5] + 1) % _V  # mutate position 5
        logits2 = model(idx2)
    # positions 0..4 must be identical; positions 5..9 may differ
    assert torch.allclose(logits1[0, :5], logits2[0, :5]), \
        "causal mask violated: position < 5 changed after mutating position 5"


def test_exceeds_block_size_raises():
    # T > block_size must raise AssertionError
    model = _small_model()
    idx = torch.randint(0, _V, (1, 21))  # block_size=20
    with pytest.raises(AssertionError):
        model(idx)
