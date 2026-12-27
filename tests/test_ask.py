from pathlib import Path

import pytest

from study_agent.ask import ask, find_quote, search
from study_agent.material import load
from study_agent.store import Store
from tests.fakes import FakeLLM

SAMPLE = Path(__file__).parent.parent / "samples" / "how-rag-works.md"


@pytest.fixture
def chunks(tmp_path):
    store, material = Store(tmp_path / "t.db"), load(SAMPLE.name, SAMPLE.read_bytes())
    return store.chunks(store.add_material(material, FakeLLM().embed([c.text for c in material.chunks])))


def reply(chunks, quote, found=True):
    target = next(c for c in chunks if "Cosine similarity measures" in c["text"])
    return {"found": found, "answer": f"The angle [passage {target['id']}], see items[1].", "citations": [{"passage": target["id"], "quote": quote}]}


def test_search_finds_the_right_passage(chunks):
    best = search(FakeLLM(), chunks, "cosine similarity measures the angle between vectors")[0]
    assert best["place"].startswith("Retrieval")


def test_answer_with_a_real_quote(chunks):
    llm = FakeLLM(reply(chunks, "measures the angle between two vectors"))
    result = ask(llm, chunks, "What does cosine similarity measure?")
    assert result["answer"] == "The angle, see items[1]."
    assert result["found"] and result["citations"][0]["place"] == "Retrieval, paragraph 1 to paragraph 2"


@pytest.mark.parametrize("quote,found", [
    ("measures the colour of two vectors", True),   # invented quote
    ("", True),
    ("measures the angle between two vectors", False)])
def test_no_answer_without_proof(chunks, quote, found):
    llm = FakeLLM(reply(chunks, quote, found))
    assert ask(llm, chunks, "What does cosine similarity measure?")["found"] is False


def test_citation_of_a_passage_that_was_not_sent(chunks):
    llm = FakeLLM({"found": True, "answer": "x", "citations": [{"passage": 9999, "quote": "the angle between"}]})
    assert ask(llm, chunks, "cosine")["found"] is False


def test_quote_check_ignores_punctuation_but_not_words():
    assert find_quote("זה, חשוב מאוד!", "אמרתי: זה חשוב מאוד לכולם")
    assert not find_quote("angle between", "triangle between us")


@pytest.mark.parametrize("quote,text,expected", [
    ("cools to 5 degrees", "It cools to -5 degrees.", False),
    ("when x > y holds", "Only when x < y holds.", False),
    ("the pages 5-10 cover", "The pages 5\u201310 cover it.", True),
    ("the dose is 1", "The dose is 1.5 mg.", False),
    ("it costs about 1", "It costs about 1,000 dollars.", False),
    ("the rate is 5", "The rate is 5.5 today.", False),
    ("the area is x 2", "The area is x^2.", False),
    ("the loop runs while x = 0", "The loop runs while x != 0.", False),
    ("waits 5 seconds now", "It waits .5 seconds now.", False),
    ("the angle", "It measures the angle.", False),
    ("שלום לכל העולם", "שָׁלוֹם לְכָל הָעוֹלָם", True),
    ("קצין צהל אמר זאת", 'קצין צה"ל אמר זאת', True)])
def test_quote_check_keeps_the_meaning(quote, text, expected):
    assert bool(find_quote(quote, text)) is expected


@pytest.mark.parametrize("answer", [
    [], None, {}, {"found": True, "answer": "x", "citations": None}, {"found": True, "answer": "x", "citations": ["a"]},
    {"found": True, "answer": "x", "citations": [{"passage": 1, "quote": None}]},
    {"found": True, "answer": "x", "citations": 5}, {"found": True, "answer": "x", "citations": True},
    {"found": True, "answer": "x", "citations": [{"passage": 1, "quote": ["the", "angle", "between"]}]}])
def test_malformed_model_output_is_not_shown(chunks, answer):
    assert ask(FakeLLM(answer), chunks, "cosine")["found"] is False


@pytest.mark.parametrize("quote,text,shown", [
    ("the drug is safe", "It is new. Nobody claims the drug is safe. Ask a doctor.", "Nobody claims the drug is safe."),
    ("the model is always right", "RAG helps. It is wrong to claim, e.g. the model is always right. Check it.",
     "It is wrong to claim, e.g. the model is always right."),
    ("THE DRUG IS SAFE!", "Is the drug safe? The drug is safe?", "The drug is safe?"),
    ("grew by 3 percent", "Sales grew by - 3 percent.", "Sales grew by - 3 percent.")])  # "- 3" may be a dash
def test_the_learner_sees_the_source_and_not_the_models_copy(quote, text, shown):
    assert find_quote(quote, text) == shown


def test_a_long_sentence_is_cut_around_the_quote():
    text = "before " * 60 + "the quoted words here " + "after " * 60
    shown = find_quote("the quoted words here", text)
    assert "the quoted words here" in shown and len(shown) < 300
    assert shown.startswith("\u2026 ") and shown.endswith(" \u2026")
