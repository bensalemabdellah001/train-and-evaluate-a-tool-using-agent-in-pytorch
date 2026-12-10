"""
End-to-end: collect trajectories → train → evaluate.
Uses a fixed seed so accuracy is deterministic.
"""
import torch
from model import (
    make_tasks, STORE, collect_trajectories, teacher_policy,
    encode_trajectory, ToolLM, train_sft, model_policy, run_trials,
    score_with_se, VOCAB,
)


def test_train_and_evaluate():
    # train on 30 teacher trajectories, check greedy accuracy on those same tasks
    torch.manual_seed(0)

    tasks = make_tasks(30, seed=0)
    traj, dropped = collect_trajectories(tasks, [STORE] * 30, teacher_policy)
    assert dropped == 0  # teacher_policy is perfect

    ids_list, mask_list = [], []
    for t in traj:
        ids, mask = encode_trajectory(t["text"])
        ids_list.append(ids)
        mask_list.append(mask)
    ids = torch.tensor(ids_list)
    mask = torch.tensor(mask_list)

    model = ToolLM(len(VOCAB), block_size=40, d_model=48, n_head=4, n_layer=1)
    gen = torch.Generator().manual_seed(0)
    losses = train_sft(model, ids, mask, steps=300, batch_size=8, lr=3e-3, generator=gen)

    # loss must decrease during training
    assert losses[-1] < losses[0]

    policy = model_policy(model, temperature=0)
    outcomes = run_trials(policy, tasks, STORE, n_trials=1)
    s = score_with_se(outcomes)

    # greedy on training tasks; actual value with these seeds is 1.0 — 0.90 is a 10% safety margin
    assert s["score"] >= 0.90
