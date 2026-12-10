from model import run_episode, STORE, teacher_policy, solve


_CALC_TASK = {"id": "t0", "kind": "calc", "question": "what is 3 + 4"}


def test_answered_correct():
    # teacher always answers correctly
    ep = run_episode(teacher_policy, _CALC_TASK, STORE)
    assert ep["status"] == "answered"
    assert ep["correct"] is True
    assert ep["answer"] == str(solve(_CALC_TASK["question"], STORE))


def test_answered_wrong():
    # policy that answers with a wrong value → correct=False
    ep = run_episode(lambda t: "<answer> 999 </answer>", _CALC_TASK, STORE)
    assert ep["status"] == "answered"
    assert ep["correct"] is False


def test_invalid_action():
    # policy that never returns a valid action
    ep = run_episode(lambda t: "not an action", _CALC_TASK, STORE)
    assert ep["status"] == "invalid"


def test_budget_exceeded():
    # policy that keeps calling tools beyond max_calls
    ep = run_episode(lambda t: "<call> lookup apple </call>", _CALC_TASK, STORE, max_calls=2)
    assert ep["status"] == "budget"
    assert len(ep["calls"]) == 2  # exactly max_calls calls were made


def test_transcript_format():
    # transcript starts with <q>...</q> and contains the answer tags
    ep = run_episode(teacher_policy, _CALC_TASK, STORE)
    assert ep["transcript"].startswith("<q> what is 3 + 4 </q>")
    assert "<answer>" in ep["transcript"]
    assert "</answer>" in ep["transcript"]
