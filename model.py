"""
Train and Evaluate a Tool-Using Agent in PyTorch

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - run_tool
import random

# ---------------------------------------------------------------- provided: do not edit
ITEMS = ["apple", "pear", "fig", "plum", "kiwi", "lime", "mango", "peach", "grape", "melon",
         "lemon", "cherry", "olive", "date", "guava", "papaya", "quince", "banana", "orange", "apricot"]
# The warehouse the lookup tool reads: item -> units in stock. Every value is different.
STORE = dict(zip(ITEMS, [17, 5, 42, 8, 31, 26, 3, 49, 12, 38, 21, 9, 44, 15, 0, 36, 28, 7, 33, 23]))
# The same warehouse after a delivery: every stock has changed.
RESTOCKED = dict(zip(ITEMS, [30, 11, 2, 47, 19, 6, 40, 13, 35, 1, 27, 45, 16, 4, 22, 10, 48, 25, 14, 39]))

SPECIAL = ["<pad>", "<unk>", "<q>", "</q>", "<call>", "</call>", "<result>", "</result>", "<answer>", "</answer>"]
VOCAB = (SPECIAL + ["what", "is", "stock", "of", "plus", "+", "-", "*", "calc", "lookup", "error"]
         + ITEMS + [str(n) for n in range(100)])
STOI = {token: i for i, token in enumerate(VOCAB)}


def solve(question, store):
    """The correct answer (an int) to a question, computed directly from the store."""
    q = question.split()
    if q[0] == "what":
        a, b = int(q[2]), int(q[4])
        return a + b if q[3] == "+" else a - b
    if len(q) == 7:
        return store[q[2]] + store[q[6]]
    return store[q[2]] + int(q[4])


def random_store(seed):
    """A warehouse with the same items and random stocks (all different, 0 to 49)."""
    values = list(range(50))
    random.Random(seed).shuffle(values)
    return dict(zip(ITEMS, values))


def make_tasks(n, seed):
    """n different tasks, one third of each kind: 'calc', 'add' and 'total'."""
    rng = random.Random(seed)
    tasks, seen = [], set()
    while len(tasks) < n:
        kind = ("calc", "add", "total")[len(tasks) % 3]
        if kind == "calc":
            a, b, op = rng.randrange(50), rng.randrange(50), rng.choice("+-")
            if op == "-" and b > a:
                a, b = b, a
            question = f"what is {a} {op} {b}"
        elif kind == "add":
            question = f"stock of {rng.choice(ITEMS)} plus {rng.randrange(50)}"
        else:
            x = rng.choice(ITEMS)
            y = rng.choice([i for i in ITEMS if i != x])
            question = f"stock of {x} plus stock of {y}"
        if question not in seen:
            seen.add(question)
            tasks.append({"id": f"s{seed}-{len(tasks):03d}", "kind": kind, "question": question})
    return tasks


def teacher_policy(transcript):
    """A scripted expert. Reads the transcript so far and returns the next correct action."""
    toks = transcript.split()
    q = toks[1:toks.index("</q>")]
    results = [toks[i + 1] for i, t in enumerate(toks) if t == "<result>"]
    if q[0] == "what":
        plan = [["calc", q[2], q[3], q[4]]]
    elif len(q) == 7:
        plan = [["lookup", q[2]], ["lookup", q[6]], ["calc", "$0", "+", "$1"]]
    else:
        plan = [["lookup", q[2]], ["calc", "$0", "+", q[4]]]
    if len(results) < len(plan):
        step = [results[int(a[1:])] if a.startswith("$") else a for a in plan[len(results)]]
        return "<call> " + " ".join(step) + " </call>"
    return "<answer> " + results[-1] + " </answer>"


def make_teacher(error_rate, seed):
    """The expert with mistakes: each action is replaced by a wrong one with probability error_rate."""
    rng = random.Random(seed)

    def policy(transcript):
        toks = teacher_policy(transcript).split()
        if rng.random() < error_rate:
            if toks[0] == "<answer>":
                toks[1] = str((int(toks[1]) + 1 + rng.randrange(5)) % 100) if toks[1].isdigit() else "0"
            elif toks[1] == "lookup":
                toks[2] = rng.choice([i for i in ITEMS if i != toks[2]])
            elif rng.random() < 0.5 and toks[2].isdigit():
                toks[2] = str(int(toks[2]) + 1)
            else:
                toks = toks[:-1]
        return " ".join(toks)

    return policy
# ---------------------------------------------------------------- end of provided code


def run_tool(name, args, store):
    """Run the calc or lookup tool; return its output as a string, or 'error'."""

    try:
        if name == "calc":
            if len(args) != 3:
                return "error"
            a, op, b = args
            if not (a.isdigit() and b.isdigit()) or op not in ("+", "-", "*"):
                return "error"
            a, b = int(a), int(b)
            if op == "+":
                return str(a + b)
            if op == "-":
                return str(a - b)
            return str(a * b)
        if name == "lookup":
            if len(args) != 1 or args[0] not in store:
                return "error"
            return str(store[args[0]])
    except Exception:
        return "error"
    return "error"

# Step 2 - parse_action
def parse_action(text):
    """Return the first action in text as a dict of type 'call', 'answer' or 'invalid'."""
    tokens = text.split()
    if not tokens:
        return {"type": "invalid"}

    first = tokens[0]
    if first == "<call>":
        close = "</call>"
    elif first == "<answer>":
        close = "</answer>"
    else:
        return {"type": "invalid"}

    if close not in tokens:
        return {"type": "invalid"}
    body = tokens[1:tokens.index(close)]

    # no other tag may appear between the opening tag and its closing tag
    if any(t.startswith("<") for t in body):
        return {"type": "invalid"}

    if first == "<call>":
        if len(body) < 1:
            return {"type": "invalid"}
        return {"type": "call", "name": body[0], "args": body[1:]}

    if len(body) != 1:
        return {"type": "invalid"}
    return {"type": "answer", "value": body[0]}

# Step 3 - run_episode
def run_episode(policy, task, store, max_calls=4):
    """Run one task: let the policy call tools until it answers, then grade the answer."""
    question = task["question"]
    transcript = "<q> " + question + " </q>"
    calls = []
    status, answer = "invalid", None

    while True:
        action = parse_action(policy(transcript))

        if action["type"] == "invalid":
            status = "invalid"
            break

        if action["type"] == "answer":
            answer = action["value"]
            transcript += " <answer> " + answer + " </answer>"
            status = "answered"
            break

        # a call
        if len(calls) >= max_calls:
            status = "budget"
            break
        name, args = action["name"], action["args"]
        result = run_tool(name, args, store)
        calls.append((name, args, result))
        transcript += " <call> " + " ".join([name] + args) + " </call> <result> " + result + " </result>"

    correct = status == "answered" and answer == str(solve(question, store))
    return {"status": status, "answer": answer, "correct": correct,
            "calls": calls, "transcript": transcript}

# Step 4 - collect_trajectories
def collect_trajectories(tasks, stores, teacher):
    """Run the teacher on every task in its store; return (kept records, number dropped)."""
    kept, dropped = [], 0
    for task, store in zip(tasks, stores):
        episode = run_episode(teacher, task, store)
        if episode["correct"]:
            kept.append({
                "id": task["id"],
                "question": task["question"],
                "text": episode["transcript"],
            })
        else:
            dropped += 1
    return kept, dropped

# Step 5 - encode_trajectory
def encode_trajectory(text, block_size=40):
    """Token ids and a 0/1 loss mask (1 = written by the model), both padded to block_size."""
    tokens = text.split()
    if len(tokens) > block_size:
        raise ValueError(f"{len(tokens)} tokens exceed block_size={block_size}")

    unk, pad = STOI["<unk>"], STOI["<pad>"]
    ids = [STOI.get(t, unk) for t in tokens]

    mask = []
    writing = False
    for t in tokens:
        if t in ("<call>", "<answer>"):      # the model starts writing
            writing = True
        elif t in ("<q>", "<result>"):       # given spans
            writing = False
        mask.append(1 if writing else 0)
        if t in ("</call>", "</answer>"):    # the closing tag is still written by the model
            writing = False

    ids += [pad] * (block_size - len(ids))
    mask += [0] * (block_size - len(mask))
    return ids, mask

# Step 6 - ToolLM
import torch
import torch.nn as nn


class ToolLM(nn.Module):
    """A small causal transformer: token ids (B, T) in, next-token logits (B, T, vocab_size) out."""

    def __init__(self, vocab_size, block_size=40, d_model=48, n_head=4, n_layer=1):
        super().__init__()
        self.block_size = block_size
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(block_size, d_model)
        self.blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(d_model, n_head, 4 * d_model, dropout=0.0,
                                       batch_first=True, norm_first=True)
            for _ in range(n_layer)
        ])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size)

    def forward(self, idx):
        B, T = idx.shape
        assert T <= self.block_size, f"sequence length {T} exceeds block_size {self.block_size}"
        pos = torch.arange(T, device=idx.device)
        x = self.tok_emb(idx) + self.pos_emb(pos)          # (B, T, d) + (T, d) broadcasts over B
        causal = torch.triu(torch.ones(T, T, dtype=torch.bool, device=idx.device), diagonal=1)
        for block in self.blocks:
            x = block(x, src_mask=causal)
        return self.head(self.ln_f(x))

# Step 7 - sft_loss
import torch
import torch.nn.functional as F


def sft_loss(logits, ids, mask):
    """Mean next-token cross-entropy over the targets whose mask is 1."""
    pred = logits[:, :-1]                                  # (B, T-1, V): position t predicts token t+1
    target = ids[:, 1:]                                    # (B, T-1)
    m = mask[:, 1:].to(pred.dtype)                         # (B, T-1): 1 where the target was written by the model

    ce = F.cross_entropy(
        pred.reshape(-1, pred.size(-1)), target.reshape(-1), reduction="none"
    ).view_as(target)                                      # (B, T-1)

    return (ce * m).sum() / m.sum().clamp(min=1)

# Step 8 - train_sft
import torch


def train_sft(model, ids, mask, steps, batch_size=32, lr=3e-3, generator=None):
    """AdamW on random batches of trajectories; returns each step's loss as a float."""
    N = ids.size(0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    model.train()
    losses = []
    for _ in range(steps):
        rows = torch.randint(0, N, (batch_size,), generator=generator)
        loss = sft_loss(model(ids[rows]), ids[rows], mask[rows])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return losses

# Step 9 - model_policy
import torch


def model_policy(model, temperature=1.0, generator=None, max_new_tokens=8):
    """Return policy(transcript) -> the model's next action as text, generated token by token.

    At temperature=0 the generator is ignored; argmax is deterministic without it.
    """
    unk = STOI["<unk>"]
    device = next(model.parameters(), torch.empty(0)).device

    def policy(transcript):
        ids = torch.tensor([[STOI.get(t, unk) for t in transcript.split()]], device=device)  # (1, T)
        out = []
        model.eval()
        with torch.no_grad():
            for _ in range(max_new_tokens):
                window = ids[:, -model.block_size:]
                logits = model(window)[:, -1]                  # (1, V)
                if temperature == 0:
                    nxt = logits.argmax(dim=-1, keepdim=True)  # (1, 1)
                else:
                    probs = F.softmax(logits / temperature, dim=-1)
                    nxt = torch.multinomial(probs, 1, generator=generator)
                ids = torch.cat([ids, nxt], dim=1)
                tok = VOCAB[nxt.item()]
                out.append(tok)
                if tok in ("</call>", "</answer>"):
                    break
        return " ".join(out)

    return policy

# Step 10 - run_trials
def run_trials(policy, tasks, store, n_trials, max_calls=4):
    """outcomes[i][j] = 1 if task i was solved in trial j; trials run one after another."""
    outcomes = [[0] * n_trials for _ in tasks]
    for j in range(n_trials):              # trial 0 fully, then trial 1, ...
        for i, task in enumerate(tasks):
            episode = run_episode(policy, task, store, max_calls)
            outcomes[i][j] = 1 if episode["correct"] else 0
    return outcomes

# Step 11 - pass_k
from math import comb


def pass_k(outcomes, k):
    """{'pass_at_k': at least one of k trials succeeds, 'pass_hat_k': all k succeed}, averaged over tasks."""
    if not outcomes:
        raise ValueError("empty outcomes")
    n = len(outcomes[0])
    if any(len(row) != n for row in outcomes):
        raise ValueError("rows differ in length")
    if not 1 <= k <= n:
        raise ValueError("need 1 <= k <= n")

    total = comb(n, k)
    at_least_one, all_ok = [], []
    for row in outcomes:
        c = sum(row)
        at_least_one.append(1 - comb(n - c, k) / total)
        all_ok.append(comb(c, k) / total)

    return {
        "pass_at_k": round(sum(at_least_one) / len(outcomes), 4),
        "pass_hat_k": round(sum(all_ok) / len(outcomes), 4),
    }

# Step 12 - score_with_se
from math import sqrt
def _sample_std(xs):
    m = sum(xs) / len(xs)
    return sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))

def score_with_se(outcomes):
    """{'score', 'se' (across tasks), 'seed_scores' (pass@1 per trial), 'seed_std'} for an outcome matrix."""

    N = len(outcomes)                  # tasks
    n = len(outcomes[0])               # trials

    score = sum(sum(row) for row in outcomes) / (N * n)

    seed_scores = [sum(row[j] for row in outcomes) / N for j in range(n)]
    seed_std = _sample_std(seed_scores) if n > 1 else None

    p = [sum(row) / n for row in outcomes]
    se = _sample_std(p) / sqrt(N) if N > 1 else None

    return {
        "score": round(score, 4),
        "se": None if se is None else round(se, 4),
        "seed_scores": [round(s, 4) for s in seed_scores],
        "seed_std": None if seed_std is None else round(seed_std, 4),
    }

# Step 13 - compare_checkpoints
import math


def compare_checkpoints(old, new):
    """{'gap', 'se_paired', 'se_unpaired', 'verdict'} for two outcome matrices on the same tasks."""
    N = len(old)
    if len(new) != N or N < 2:
        raise ValueError("need the same number (>= 2) of tasks in both matrices")

    d = [sum(rn) / len(rn) - sum(ro) / len(ro) for ro, rn in zip(old, new)]
    gap = sum(d) / N
    s_d = sqrt(sum((x - gap) ** 2 for x in d) / (N - 1))
    se_paired = s_d / sqrt(N)

    # N >= 2 is enforced above, so score_with_se always returns a float (not None) for se here
    se_unpaired = sqrt(score_with_se(old)["se"] ** 2 + score_with_se(new)["se"] ** 2)

    if gap > 2 * se_paired:
        verdict = "new is better"
    elif gap < -2 * se_paired:
        verdict = "new is worse"
    else:
        verdict = "cannot tell"

    return {
        "gap": round(gap, 4),
        "se_paired": round(se_paired, 4),
        "se_unpaired": round(se_unpaired, 4),
        "verdict": verdict,
    }

# Step 14 - contamination_report
from math import sqrt

def _norm(q):
    return " ".join(q.lower().split())


def contamination_report(tasks, outcomes, train_questions):
    """Score the tasks whose question is in the training data and the held-out tasks separately."""
    train = {_norm(q) for q in train_questions}

    rows = {"seen": [], "held_out": []}
    for task, row in zip(tasks, outcomes):
        side = "seen" if _norm(task["question"]) in train else "held_out"
        rows[side].append(row)

    report = {}
    for side in ("seen", "held_out"):
        if rows[side]:
            s = score_with_se(rows[side])
            report[side] = {"n": len(rows[side]), "score": s["score"], "se": s["se"]}
        else:
            report[side] = {"n": 0, "score": None, "se": None}

    seen, held = report["seen"], report["held_out"]
    gap = None
    if seen["score"] is not None and held["score"] is not None:
        gap = round(seen["score"] - held["score"], 4)
    se_gap = None
    if seen["se"] is not None and held["se"] is not None:
        se_gap = round(sqrt(seen["se"] ** 2 + held["se"] ** 2), 4)

    return {"seen": seen, "held_out": held, "gap": gap, "se_gap": se_gap}

