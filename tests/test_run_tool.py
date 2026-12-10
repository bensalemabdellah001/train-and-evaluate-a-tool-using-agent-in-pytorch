import pytest
from model import run_tool, STORE


def test_calc_add():
    # basic addition
    assert run_tool("calc", ["3", "+", "4"], STORE) == "7"


def test_calc_sub():
    # basic subtraction
    assert run_tool("calc", ["9", "-", "5"], STORE) == "4"


def test_calc_mul():
    # basic multiplication
    assert run_tool("calc", ["6", "*", "7"], STORE) == "42"


def test_lookup_known():
    # apple has stock 17 in STORE
    assert run_tool("lookup", ["apple"], STORE) == "17"


@pytest.mark.parametrize("name,args,reason", [
    ("calc",    ["3", "+"],         "wrong arg count"),
    ("calc",    ["x", "+", "4"],    "non-digit operand"),
    ("calc",    ["3", "^", "4"],    "unknown operator"),
    ("unknown", [],                 "unknown tool"),
    ("lookup",  ["baditem"],        "unknown store key"),
])
def test_errors_return_error_string(name, args, reason):
    # errors must return "error", never raise
    assert run_tool(name, args, STORE) == "error", reason
