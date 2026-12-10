"""
Additional tests: fuzz coverage, property checks, loop-order and
seed reproducibility, generalisation, and mutation-detection cases.
"""

import itertools
import random

import pytest
import torch

from model import (
    RESTOCKED, STOI, STORE, VOCAB,
    collect_trajectories, compare_checkpoints, encode_trajectory,
    make_tasks, model_policy, parse_action, pass_k, random_store,
    run_episode, run_tool, run_trials, score_with_se, solve,
    teacher_policy, train_sft, ToolLM,
)

# ── parse_action fuzz ────────────────────────────────────────────────────────

def test_parse_action_never_raises():
    # 200 random token sequences from VOCAB: never raise, always return a valid type
    rng = random.Random(123)
    for _ in range(200):
        length = rng.randint(0, 10)
        text = " ".join(rng.choice(VOCAB) for _ in range(length))
        result = parse_action(text)
        assert isinstance(result, dict)
        assert result["type"] in ("call", "answer", "invalid")


# ── run_tool fuzz ────────────────────────────────────────────────────────────

def test_run_tool_never_raises():
    # random tool names and args never raise; result is always a string
    rng = random.Random(456)
    tools = ["calc", "lookup", "unknown"]
    for _ in range(200):
        name = rng.choice(tools)
        args = [rng.choice(VOCAB) for _ in range(rng.randint(0, 5))]
        result = run_tool(name, args, STORE)
        assert isinstance(result, str)


# ── teacher correctness ──────────────────────────────────────────────────────

def test_teacher_correct_on_store():
    # teacher_policy solves every kind of task on STORE
    for task in make_tasks(30, seed=0):
        ep = run_episode(teacher_policy, task, STORE)
        assert ep["correct"] is True, f"teacher failed on STORE: {task['question']}"


def test_teacher_correct_on_restocked():
    # teacher_policy solves every task on the RESTOCKED warehouse (different values)
    for task in make_tasks(30, seed=0):
        ep = run_episode(teacher_policy, task, RESTOCKED)
        assert ep["correct"] is True, f"teacher failed on RESTOCKED: {task['question']}"


# ── pass_k properties ────────────────────────────────────────────────────────

def test_pass_k_at_1_both_equal_success_rate():
    # at k=1, pass@1 and pass^1 both equal the per-task mean success rate
    outcomes = [[1, 0, 1], [0, 1, 0], [1, 1, 1]]
    r = pass_k(outcomes, k=1)
    assert r["pass_at_k"] == pytest.approx(r["pass_hat_k"])


def test_pass_k_monotonicity():
    # pass@k is non-decreasing in k; pass^k is non-increasing in k
    outcomes = [[1, 0, 1, 1], [0, 0, 1, 0], [1, 1, 1, 1], [0, 1, 0, 0]]
    at_ks = [pass_k(outcomes, k)["pass_at_k"] for k in range(1, 5)]
    hat_ks = [pass_k(outcomes, k)["pass_hat_k"] for k in range(1, 5)]
    for i in range(len(at_ks) - 1):
        assert at_ks[i] <= at_ks[i + 1] + 1e-9, f"pass@k decreased at k={i + 1}"
        assert hat_ks[i] >= hat_ks[i + 1] - 1e-9, f"pass^k increased at k={i + 1}"


# ── score_with_se properties ─────────────────────────────────────────────────

def test_score_equals_mean_seed_scores():
    # overall score = mean(seed_scores)  [average over trials equals average over tasks×trials]
    outcomes = [[1, 0, 1], [0, 1, 0], [1, 1, 1]]
    r = score_with_se(outcomes)
    assert r["score"] == pytest.approx(sum(r["seed_scores"]) / len(r["seed_scores"]))


def test_score_permutation_invariant():
    # permuting trials or tasks leaves the score unchanged
    outcomes = [[1, 0], [1, 1], [0, 0]]
    base = score_with_se(outcomes)["score"]
    for perm in itertools.permutations(range(2)):
        scrambled = [[row[j] for j in perm] for row in outcomes]
        assert score_with_se(scrambled)["score"] == pytest.approx(base)
    for perm in itertools.permutations(range(3)):
        scrambled = [outcomes[i] for i in perm]
        assert score_with_se(scrambled)["score"] == pytest.approx(base)


# ── compare_checkpoints properties ──────────────────────────────────────────

def test_compare_checkpoints_antisymmetry():
    # swapping old and new flips the gap sign and preserves se_paired
    old = [[1, 0], [0, 0], [1, 1]]
    new = [[1, 1], [1, 0], [1, 1]]
    r_on = compare_checkpoints(old, new)
    r_no = compare_checkpoints(new, old)
    assert r_on["gap"] == pytest.approx(-r_no["gap"])
    assert r_on["se_paired"] == pytest.approx(r_no["se_paired"])


def test_compare_checkpoints_pairing_helps():
    # on strongly correlated checkpoints, se_paired <= se_unpaired
    old = [[1, 1], [0, 0], [1, 1], [0, 0]]  # tasks consistently easy or hard
    new = [[1, 1], [0, 1], [1, 1], [0, 1]]  # slightly better on hard tasks
    r = compare_checkpoints(old, new)
    assert r["se_paired"] <= r["se_unpaired"] + 1e-9


# ── run_trials: loop order and seed reproducibility ──────────────────────────

def test_run_trials_loop_order_is_trials_outer():
    # run_trials must iterate trials in the outer loop and tasks in the inner loop;
    # a counting policy makes this observable
    counter = itertools.count(1)

    def counting_policy(transcript):
        n = next(counter)
        toks = transcript.split()
        q = " ".join(toks[toks.index("<q>") + 1 : toks.index("</q>")])
        correct = str(solve(q, STORE))
        # odd calls → correct answer; even calls → wrong answer
        return f"<answer> {correct} </answer>" if n % 2 == 1 else "<answer> 0 </answer>"

    tasks = [
        {"id": "t0", "kind": "calc", "question": "what is 3 + 4"},
        {"id": "t1", "kind": "calc", "question": "what is 5 + 6"},
    ]
    outcomes = run_trials(counting_policy, tasks, STORE, n_trials=2)
    # trials-outer: call order (t0,tr0)=1[odd→1], (t1,tr0)=2[even→0],
    #                             (t0,tr1)=3[odd→1], (t1,tr1)=4[even→0]
    assert outcomes == [[1, 1], [0, 0]]


def test_run_trials_seeded_reproducible():
    # same model seed + generator seed → identical outcome matrices
    tasks = make_tasks(3, seed=0)

    torch.manual_seed(42)
    m1 = ToolLM(len(VOCAB), block_size=40, d_model=16, n_head=2, n_layer=1)
    p1 = model_policy(m1, temperature=1.0, generator=torch.Generator().manual_seed(1))
    out1 = run_trials(p1, tasks, STORE, n_trials=2)

    torch.manual_seed(42)
    m2 = ToolLM(len(VOCAB), block_size=40, d_model=16, n_head=2, n_layer=1)
    p2 = model_policy(m2, temperature=1.0, generator=torch.Generator().manual_seed(1))
    out2 = run_trials(p2, tasks, STORE, n_trials=2)

    assert out1 == out2


# ── model_policy: exhausted budget → invalid episode ────────────────────────

class _NeverStop:
    """Stub that never generates a closing tag."""
    block_size = 40

    def parameters(self):
        return iter([])

    def eval(self):
        return self

    def __call__(self, idx):
        B, T = idx.shape
        logits = torch.full((B, T, len(VOCAB)), 1.0)
        logits[:, :, STOI["</call>"]] = -100.0
        logits[:, :, STOI["</answer>"]] = -100.0
        return logits


def test_model_policy_no_stop_gives_invalid_episode():
    # when max_new_tokens runs out without </call> or </answer>, run_episode must report invalid
    task = {"id": "t0", "kind": "calc", "question": "what is 3 + 4"}
    policy = model_policy(_NeverStop(), temperature=0, max_new_tokens=5)
    ep = run_episode(policy, task, STORE)
    assert ep["status"] == "invalid"


# ── generalisation ───────────────────────────────────────────────────────────

def test_generalisation():
    """Train on 150 varied-store tasks; evaluate greedily on 20 non-overlapping held-out tasks.

    Training on varied stores forces tool use rather than value memorisation.
    The printed score is the primary result; the threshold is intentionally conservative.
    """
    torch.manual_seed(0)
    train_tasks = make_tasks(150, seed=5)
    stores = [random_store(i + 100) for i in range(150)]
    train_q = {t["question"] for t in train_tasks}
    held_tasks = [t for t in make_tasks(200, seed=6) if t["question"] not in train_q][:20]
    assert len(held_tasks) >= 10, "too few held-out tasks"

    traj, _ = collect_trajectories(train_tasks, stores, teacher_policy)
    ids_list, mask_list = [], []
    for t in traj:
        ids, mask = encode_trajectory(t["text"])
        ids_list.append(ids)
        mask_list.append(mask)
    ids = torch.tensor(ids_list)
    mask = torch.tensor(mask_list)

    model = ToolLM(len(VOCAB), block_size=40, d_model=48, n_head=4, n_layer=1)
    gen = torch.Generator().manual_seed(0)
    train_sft(model, ids, mask, steps=500, batch_size=16, lr=3e-3, generator=gen)

    policy = model_policy(model, temperature=0)
    outcomes = run_trials(policy, held_tasks, STORE, n_trials=1)
    s = score_with_se(outcomes)
    # actual value with these seeds is 0.900; threshold is a 30% safety margin
    print(f"\ngeneralisation accuracy (seed=0, 500 steps, 150 varied-store tasks): {s['score']:.3f}")
    assert s["score"] >= 0.60
