import math
import pytest
from model import score_with_se


def test_hand_computed_symmetric():
    # 2 tasks, 2 trials: [[1,0],[0,1]]
    # score = 2/4 = 0.5; seed_scores = [0.5, 0.5]; seed_std = 0; se = 0
    r = score_with_se([[1, 0], [0, 1]])
    assert r["score"] == pytest.approx(0.5)
    assert r["seed_scores"] == [0.5, 0.5]
    assert r["seed_std"] == pytest.approx(0.0)
    assert r["se"] == pytest.approx(0.0)


def test_one_trial_seed_std_is_none():
    # sample std of one number is undefined
    r = score_with_se([[1], [0], [1]])
    assert r["seed_std"] is None


def test_one_task_se_is_none():
    # SE across tasks requires at least 2 tasks
    r = score_with_se([[1, 0, 1]])
    assert r["se"] is None


def test_all_correct():
    # perfect scores collapse to 1.0 with zero variance
    r = score_with_se([[1, 1], [1, 1]])
    assert r["score"] == pytest.approx(1.0)
    assert r["seed_std"] == pytest.approx(0.0)
    assert r["se"] == pytest.approx(0.0)


def test_nontrivial_score():
    # 3 tasks × 4 trials: hand-verify the mean
    outcomes = [[1, 1, 0, 0], [1, 0, 1, 0], [0, 0, 0, 0]]
    r = score_with_se(outcomes)
    # total successes = 2+2+0 = 4; cells = 12
    assert r["score"] == pytest.approx(4 / 12, rel=1e-4)
