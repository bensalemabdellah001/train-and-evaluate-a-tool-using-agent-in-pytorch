import torch
from model import ToolLM, train_sft, encode_trajectory, VOCAB, make_tasks, STORE, teacher_policy, collect_trajectories


_V = len(VOCAB)


def _tiny_data():
    # 3 teacher trajectories for fast training tests
    tasks = make_tasks(9, seed=0)
    traj, _ = collect_trajectories(tasks, [STORE] * 9, teacher_policy)
    ids_list, mask_list = [], []
    for t in traj[:3]:
        ids, mask = encode_trajectory(t["text"])
        ids_list.append(ids)
        mask_list.append(mask)
    return torch.tensor(ids_list), torch.tensor(mask_list)


def test_returns_loss_list():
    # train_sft returns a list of exactly `steps` floats
    torch.manual_seed(0)
    model = ToolLM(_V, block_size=40, d_model=16, n_head=2, n_layer=1)
    ids, mask = _tiny_data()
    losses = train_sft(model, ids, mask, steps=5)
    assert len(losses) == 5
    assert all(isinstance(l, float) for l in losses)


def test_loss_decreases():
    # loss on a tiny dataset should drop over 100 steps
    torch.manual_seed(0)
    model = ToolLM(_V, block_size=40, d_model=16, n_head=2, n_layer=1)
    ids, mask = _tiny_data()
    losses = train_sft(model, ids, mask, steps=100, lr=3e-3,
                       generator=torch.Generator().manual_seed(0))
    assert losses[-1] < losses[0]


def test_same_seed_same_losses():
    # identical seeds must produce identical loss curves
    ids, mask = _tiny_data()

    torch.manual_seed(0)
    m1 = ToolLM(_V, block_size=40, d_model=16, n_head=2, n_layer=1)
    l1 = train_sft(m1, ids, mask, steps=10, generator=torch.Generator().manual_seed(7))

    torch.manual_seed(0)
    m2 = ToolLM(_V, block_size=40, d_model=16, n_head=2, n_layer=1)
    l2 = train_sft(m2, ids, mask, steps=10, generator=torch.Generator().manual_seed(7))

    assert l1 == l2
