import torch
from model import run_trials, STORE, make_tasks, teacher_policy, model_policy, ToolLM, VOCAB


def test_matrix_shape():
    # outcomes is (n_tasks, n_trials)
    tasks = make_tasks(3, seed=0)
    outcomes = run_trials(teacher_policy, tasks, STORE, n_trials=2)
    assert len(outcomes) == 3
    assert all(len(row) == 2 for row in outcomes)


def test_greedy_policy_gives_identical_columns():
    # temperature=0 is deterministic → all trials identical per task
    torch.manual_seed(0)
    model = ToolLM(len(VOCAB), block_size=40, d_model=16, n_head=2, n_layer=1)
    policy = model_policy(model, temperature=0)
    tasks = make_tasks(3, seed=0)
    outcomes = run_trials(policy, tasks, STORE, n_trials=3)
    for row in outcomes:
        assert row[0] == row[1] == row[2]


def test_teacher_policy_all_correct():
    # the perfect teacher solves every task in every trial
    tasks = make_tasks(3, seed=0)
    outcomes = run_trials(teacher_policy, tasks, STORE, n_trials=2)
    assert all(all(v == 1 for v in row) for row in outcomes)
