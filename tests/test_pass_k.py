import pytest
from model import pass_k


def test_hand_computed():
    # 1 task, 4 trials, 1 success (c=1, n=4, k=2)
    # pass@2 = 1 - C(3,2)/C(4,2) = 1 - 3/6 = 0.5
    # pass^2 = C(1,2)/C(4,2) = 0/6 = 0.0
    r = pass_k([[1, 0, 0, 0]], k=2)
    assert r["pass_at_k"] == pytest.approx(0.5)
    assert r["pass_hat_k"] == pytest.approx(0.0)


def test_pass_at_1_equals_success_rate():
    # pass@1 = c/n per task; average equals total_successes / (N*n)
    outcomes = [[1, 0, 1, 1], [0, 0, 1, 0], [1, 1, 1, 1]]
    r = pass_k(outcomes, k=1)
    total = sum(sum(row) for row in outcomes)
    n_total = sum(len(row) for row in outcomes)
    assert r["pass_at_k"] == pytest.approx(total / n_total, rel=1e-4)


def test_pass_hat_le_pass_at_always():
    # pass^k <= pass@k by Vandermonde's identity
    outcomes = [[1, 0, 1, 0], [0, 0, 0, 1], [1, 1, 0, 0]]
    for k in range(1, 5):
        r = pass_k(outcomes, k=k)
        assert r["pass_hat_k"] <= r["pass_at_k"] + 1e-9


@pytest.mark.parametrize("bad,k,reason", [
    ([],            1, "empty outcomes"),
    ([[1, 0], [1]], 1, "ragged rows"),
    ([[1, 0]],      0, "k < 1"),
    ([[1, 0]],      3, "k > n"),
])
def test_errors(bad, k, reason):
    with pytest.raises(ValueError, match="."):
        pass_k(bad, k)
