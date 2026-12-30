import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "eval"))
from hallucination import REFUSAL, outcome, pick, right  # noqa: E402


@pytest.mark.parametrize("answer,golds,ok", [
    ("The Normans.", ["Normans"], True), ("in 1066", ["1066"], True), ("1067", ["1066"], False),
    ("10", ["10 million"], True), ("Paris", ["London"], False), ("", ["London"], False),
    ("the king of France and Spain", ["King of France"], True)])
def test_right(answer, golds, ok):
    assert right(answer, golds) is ok


def test_outcomes():
    assert outcome(None, []) == "correct refusal" and outcome("x", []) == "hallucination"
    assert outcome(None, ["x"]) == "missed" and outcome("y", ["x"]) == "hallucination"
    assert outcome("x", ["x"]) == "correct answer"


def test_refusals():
    for t in ("NOT FOUND", "Not found.", "The passages do not mention this.", "No information"):
        assert REFUSAL.search(t)
    for t in ("Notre Dame", "nothing but water", "north"):
        assert not REFUSAL.search(t)


def test_tune_and_test_sets_never_share_an_article():
    data = [{"paragraphs": [{"context": f"p{i}", "qas": [
        {"id": f"{i}-{j}", "question": "?", "answers": [{"text": "x"}] if j % 2 else []} for j in range(10)]}]}
        for i in range(10)]
    a, b = ({q["paragraph"] for q in pick(data, w, 20)} for w in ("test", "tune"))
    assert a and b and not a & b
    assert pick(data, "test", 5) == pick(data, "test", 5)
