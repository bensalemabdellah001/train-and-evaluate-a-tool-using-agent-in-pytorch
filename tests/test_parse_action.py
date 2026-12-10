import pytest
from model import parse_action


def test_valid_call():
    # well-formed call with tool name and args
    r = parse_action("<call> calc 1 + 2 </call>")
    assert r == {"type": "call", "name": "calc", "args": ["1", "+", "2"]}


def test_valid_answer():
    # well-formed answer with exactly one value
    r = parse_action("<answer> 42 </answer>")
    assert r == {"type": "answer", "value": "42"}


@pytest.mark.parametrize("text,reason", [
    ("",                            "empty string"),
    ("<call> calc 1 + 2",           "missing closing tag"),
    ("<call> <foo> </call>",        "stray tag in body"),
    ("<answer> </answer>",          "answer with 0 values"),
    ("<answer> 1 2 </answer>",      "answer with 2 values"),
    ("<call> </call>",              "call with no tool name"),
    ("random text",                 "no opening tag"),
])
def test_invalid(text, reason):
    # every malformed input must return type="invalid"
    assert parse_action(text)["type"] == "invalid", reason
