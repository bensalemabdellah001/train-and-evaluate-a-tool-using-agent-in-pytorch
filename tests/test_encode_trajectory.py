import pytest
from model import encode_trajectory, STOI


# A complete trajectory: question → call → result → answer
_TEXT = "<q> what is 1 + 2 </q> <call> calc 1 + 2 </call> <result> 3 </result> <answer> 3 </answer>"
# positions where the model writes: <call>(7) body(8-12) </call>(12) <answer>(16) body(17) </answer>(18)
_MODEL_POSITIONS = {7, 8, 9, 10, 11, 12, 16, 17, 18}


def test_padding():
    # output is always exactly block_size long
    ids, mask = encode_trajectory(_TEXT, block_size=40)
    assert len(ids) == 40
    assert len(mask) == 40


def test_unk_for_unknown_tokens():
    # out-of-vocabulary words map to <unk>
    ids, _ = encode_trajectory("<q> unknownword </q> <answer> 7 </answer>", block_size=20)
    assert STOI["<unk>"] in ids


def test_mask_model_tokens():
    # mask is 1 exactly on <call>, call body, </call>, <answer>, answer body, </answer>
    ids, mask = encode_trajectory(_TEXT, block_size=40)
    tokens = _TEXT.split()
    for i, m in enumerate(mask[: len(tokens)]):
        expected = 1 if i in _MODEL_POSITIONS else 0
        assert m == expected, f"pos {i} ('{tokens[i]}'): expected mask {expected}, got {m}"
    assert all(m == 0 for m in mask[len(tokens) :])  # padding positions are 0


def test_result_resets_mask_to_zero():
    # <result> must turn writing off even if the model was still writing (no preceding </call>)
    text = "<call> lookup apple <result> 17 </result>"
    _, mask = encode_trajectory(text, block_size=10)
    # positions: <call>(0)=1, lookup(1)=1, apple(2)=1, <result>(3)=0, 17(4)=0, </result>(5)=0
    assert mask[3] == 0, "<result> must turn writing off"


def test_exceeds_block_size_raises():
    # sequences longer than block_size must raise ValueError
    with pytest.raises(ValueError):
        encode_trajectory(" ".join(["word"] * 41), block_size=40)
