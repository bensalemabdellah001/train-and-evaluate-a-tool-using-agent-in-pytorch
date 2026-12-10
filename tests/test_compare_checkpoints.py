import pytest
from model import compare_checkpoints


def test_clear_improvement():
    # old always fails, new always succeeds → "new is better"
    old = [[0, 0, 0, 0]] * 4
    new = [[1, 1, 1, 1]] * 4
    r = compare_checkpoints(old, new)
    assert r["verdict"] == "new is better"
    assert r["gap"] > 0


def test_clear_regression():
    # swapped: old is perfect, new always fails → "new is worse"
    r = compare_checkpoints([[1, 1, 1, 1]] * 4, [[0, 0, 0, 0]] * 4)
    assert r["verdict"] == "new is worse"
    assert r["gap"] < 0


def test_identical_matrices():
    # no difference → gap 0, verdict "cannot tell"
    matrix = [[1, 0], [0, 1], [1, 1]]
    r = compare_checkpoints(matrix, matrix)
    assert r["verdict"] == "cannot tell"
    assert r["gap"] == pytest.approx(0.0)


def test_small_negative_gap_cannot_tell():
    # gap < 0 but |gap| < 2*se_paired → "cannot tell", not "new is worse"
    # d = [-0.5, 0, 0]; gap ≈ -0.167; se_paired ≈ 0.167 → |gap| < 2*se
    old = [[1, 1], [0, 0], [1, 0]]
    new = [[1, 0], [0, 0], [1, 0]]
    r = compare_checkpoints(old, new)
    assert r["verdict"] == "cannot tell"


@pytest.mark.parametrize("old,new,reason", [
    ([[1], [0]],  [[1]],      "mismatched task count"),
    ([[1]],       [[1]],      "fewer than 2 tasks"),
])
def test_errors(old, new, reason):
    with pytest.raises(ValueError):
        compare_checkpoints(old, new)
