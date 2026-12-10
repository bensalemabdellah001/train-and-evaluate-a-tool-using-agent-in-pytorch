import torch
import torch.nn as nn
from model import model_policy, ToolLM, VOCAB, STOI


_V = len(VOCAB)
_TRANSCRIPT = "<q> what is 3 + 4 </q>"


def _tiny_model(seed=0):
    torch.manual_seed(seed)
    return ToolLM(_V, block_size=20, d_model=16, n_head=2, n_layer=1)


class _StubAlwaysAnswer:
    """Parameter-less stub: always puts max logit on </answer>."""
    block_size = 20

    def parameters(self):
        return iter([])

    def eval(self):
        return self

    def __call__(self, idx):
        B, T = idx.shape
        logits = torch.zeros(B, T, _V)
        logits[:, :, STOI["</answer>"]] = 100.0
        return logits


class _StubNeverStop:
    """Parameter-less stub: never generates a stopping token."""
    block_size = 20

    def parameters(self):
        return iter([])

    def eval(self):
        return self

    def __call__(self, idx):
        B, T = idx.shape
        logits = torch.full((B, T, _V), 1.0)
        logits[:, :, STOI["</call>"]] = -100.0
        logits[:, :, STOI["</answer>"]] = -100.0
        return logits


def test_temperature0_deterministic():
    # greedy policy returns the same string on repeated calls
    policy = model_policy(_tiny_model(), temperature=0)
    assert policy(_TRANSCRIPT) == policy(_TRANSCRIPT)


def test_same_seed_same_sample():
    # equal generator seeds produce equal outputs
    model = _tiny_model()
    r1 = model_policy(model, temperature=1.0, generator=torch.Generator().manual_seed(1))(_TRANSCRIPT)
    r2 = model_policy(model, temperature=1.0, generator=torch.Generator().manual_seed(1))(_TRANSCRIPT)
    assert r1 == r2


def test_stops_at_closing_tag():
    # generation must end immediately after </answer> (or </call>)
    policy = model_policy(_StubAlwaysAnswer(), temperature=0, max_new_tokens=50)
    result = policy(_TRANSCRIPT)
    assert result == "</answer>"


def test_max_new_tokens_respected():
    # when no stop token is ever produced, output length <= max_new_tokens
    policy = model_policy(_StubNeverStop(), temperature=0, max_new_tokens=3)
    result = policy(_TRANSCRIPT)
    assert len(result.split()) <= 3


def test_context_cropped_to_block_size():
    # a transcript longer than block_size must not raise
    model = _tiny_model()   # block_size=20
    long_transcript = " ".join(["what"] * 25)  # 25 tokens > block_size
    policy = model_policy(model, temperature=0, max_new_tokens=5)
    result = policy(long_transcript)
    assert isinstance(result, str)


def test_works_with_parameterless_stub():
    # model_policy must not crash when the model has no parameters
    policy = model_policy(_StubAlwaysAnswer(), temperature=0)
    result = policy(_TRANSCRIPT)
    assert isinstance(result, str)
