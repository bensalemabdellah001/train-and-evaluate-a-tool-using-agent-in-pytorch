import pytest
from model import contamination_report, make_tasks, STORE


_TASKS = [
    {"id": "t0", "kind": "calc", "question": "what is 3 + 4"},
    {"id": "t1", "kind": "calc", "question": "what is 1 - 1"},
    {"id": "t2", "kind": "calc", "question": "what is 2 + 2"},
    {"id": "t3", "kind": "calc", "question": "what is 5 - 3"},
]
_OUTCOMES = [[1, 1], [0, 0], [1, 1], [0, 0]]


def test_normalization():
    # matching is case- and whitespace-insensitive
    r = contamination_report(_TASKS[:2], _OUTCOMES[:2], ["What is 3 + 4"])
    assert r["seen"]["n"] == 1
    assert r["held_out"]["n"] == 1


def test_counts_sum_to_total():
    # n_seen + n_held_out equals the number of tasks
    train_q = [t["question"] for t in _TASKS[:2]]
    r = contamination_report(_TASKS, _OUTCOMES, train_q)
    assert r["seen"]["n"] + r["held_out"]["n"] == len(_TASKS)


def test_all_seen_held_out_is_none():
    # when all tasks are seen, held_out side has score=None and gap=None
    r = contamination_report(_TASKS[:1], _OUTCOMES[:1], ["what is 3 + 4"])
    assert r["held_out"]["n"] == 0
    assert r["held_out"]["score"] is None
    assert r["gap"] is None


def test_gap_and_se_gap():
    # seen score 1.0, held_out score 0.0 → gap = 1.0
    # tasks 0,1 seen (scores 1.0, 0.0); tasks 2,3 held-out (scores 1.0, 0.0)
    # seen score = 0.5, held-out score = 0.5, gap = 0.0
    train_q = [_TASKS[0]["question"], _TASKS[1]["question"]]
    r = contamination_report(_TASKS, _OUTCOMES, train_q)
    assert r["gap"] == pytest.approx(0.0)
    assert r["seen"]["score"] == pytest.approx(0.5)
    assert r["held_out"]["score"] == pytest.approx(0.5)
    assert r["se_gap"] is not None
