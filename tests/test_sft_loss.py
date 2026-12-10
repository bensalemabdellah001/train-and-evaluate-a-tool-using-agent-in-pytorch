import math
import pytest
import torch
from model import sft_loss, VOCAB


_V = len(VOCAB)


def test_masked_out_token_does_not_affect_loss():
    # changing a target token at a mask=0 position must leave the loss unchanged
    torch.manual_seed(0)
    B, T = 2, 10
    logits = torch.randn(B, T, _V)
    ids = torch.randint(0, _V, (B, T))
    mask = torch.zeros(B, T, dtype=torch.long)
    mask[:, 5:] = 1  # only positions 5..9 are model-written

    loss_before = sft_loss(logits, ids, mask).item()
    ids2 = ids.clone()
    ids2[:, 2] = (ids[:, 2] + 1) % _V  # position 2 has mask=0 → excluded from loss
    loss_after = sft_loss(logits, ids2, mask).item()

    assert loss_before == pytest.approx(loss_after)


def test_uniform_logits_give_log_vocab_loss():
    # uniform logits → cross-entropy ≈ ln(vocab_size)
    B, T = 2, 10
    logits = torch.ones(B, T, _V)
    ids = torch.zeros(B, T, dtype=torch.long)
    mask = torch.ones(B, T, dtype=torch.long)
    loss = sft_loss(logits, ids, mask).item()
    assert loss == pytest.approx(math.log(_V), rel=1e-4)


def test_all_zero_mask_no_nan():
    # all-zero mask → loss is 0, not NaN
    torch.manual_seed(1)
    B, T = 2, 10
    logits = torch.randn(B, T, _V)
    ids = torch.randint(0, _V, (B, T))
    mask = torch.zeros(B, T, dtype=torch.long)
    loss = sft_loss(logits, ids, mask)
    assert not torch.isnan(loss)
    assert loss.item() == pytest.approx(0.0)
