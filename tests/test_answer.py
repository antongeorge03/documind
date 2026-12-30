import json

import pytest

from documind.answer import find_quote

HANDBOOK = b"Employees get 25 vacation days a year.\n\nThe office in Leipzig opens at 8 in the morning."
QUOTE = "Employees get 25 vacation days a year."


def j(**k):
    return json.dumps(k)


@pytest.fixture
def ask(client, login, ai):
    me = login()
    client.post("/api/documents", files={"file": ("handbook.txt", HANDBOOK)}, headers=me)

    def go(*replies, question="How many vacation days do employees get?"):
        ai.replies[:], ai.asked[:] = list(replies), []
        return client.post("/api/ask", json={"question": question}, headers=me).json()
    return go


def test_supported_answer_comes_with_its_source(ask, ai):
    r = ask(j(quote=QUOTE, answer="25"), j(reason="same", supported=True))
    assert (r["found"], r["answer"], r["quote"], r["source"]["document"]) == (True, "25", QUOTE, "handbook.txt")
    draft, judge = ai.asked
    assert QUOTE in draft["messages"][1]["content"] and draft["reasoning_effort"] == "none"
    shape = draft["response_format"]["json_schema"]
    assert shape["strict"] and list(shape["schema"]["properties"]) == ["quote", "answer"]
    assert "Proposed answer: 25" in judge["messages"][1]["content"]
    assert judge["response_format"]["json_schema"]["schema"]["properties"]["supported"] == {"type": "boolean"}
    assert draft["temperature"] == 0


def test_invented_quote_is_caught_by_code_without_asking_the_model_again(ask, ai):
    r = ask(j(quote="Employees get 40 vacation days a year.", answer="40"))
    assert not r["found"] and r["answer"] is None and "could not point to words" in r["why"] and len(ai.asked) == 1


def test_judge_can_reject_a_real_quote(ask):
    r = ask(j(quote=QUOTE, answer="25"), j(reason="asks about contractors", supported=False),
            question="How many vacation days do contractors get?")
    assert not r["found"] and "second check" in r["why"]


@pytest.mark.parametrize("replies", [
    [j(quote="", answer="")], ["I think it is 25!"], ["[1, 2]"], ["{broken"], [j(quote=None, answer=None)],
    [j(quote=QUOTE, answer="25"), "maybe"], [j(quote=QUOTE, answer="25"), j(supported="true")]])
def test_anything_unclear_means_not_found(ask, replies):
    assert ask(*replies)["found"] is False


@pytest.mark.parametrize("replies", [["STUCK"], [j(quote=QUOTE, answer="25"), "STUCK"]])
def test_a_model_stuck_repeating_itself_means_not_found(ask, replies):
    assert ask(*replies)["found"] is False


def test_json_inside_other_text_is_still_read(ask):
    assert ask(f"```json\n{j(quote=QUOTE, answer='25')}\n```", j(supported=True))["found"]


def test_no_documents_means_no_model_call(client, login, ai):
    r = client.post("/api/ask", json={"question": "Anything?"}, headers=login()).json()
    assert not r["found"] and ai.asked == []


def test_braces_in_a_document_do_not_break_the_prompt(client, login, ai):
    me = login()
    client.post("/api/documents", files={"file": ("a.md", b"Set the value {name} to three in {config}.")}, headers=me)
    ai.replies[:] = [j(quote="Set the value {name} to three", answer="three"), j(supported=True)]
    assert client.post("/api/ask", json={"question": "What is {name} set to?"}, headers=me).json()["found"]


def test_find_quote():
    hits = [{"text": "He said \u201cit\u2019s  done\u201d\nin May 1999."}, {"text": "Other"}]
    assert find_quote('said "it\'s done" in may', hits) is hits[0]
    assert find_quote("May 199", hits) is None  # whole words only
    assert find_quote("May 1999", hits) is None  # too short to prove anything
