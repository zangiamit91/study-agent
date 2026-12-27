import pytest

from study_agent.coach import MAX_SEARCHES, MAX_STEPS, Coach
from study_agent.llm import LLMBusy, LLMError, ToolCall
from study_agent.material import load
from study_agent.store import Store
from tests.fakes import FakeLLM

TEXT = b"# Agents\n\nA maximum number of steps stops endless loops in an agent."


@pytest.fixture
def store(tmp_path):
    store, material = Store(tmp_path / "t.db"), load("a.md", TEXT)
    store.add_material(material, FakeLLM().embed([c.text for c in material.chunks]))
    return store


def question(**changes):
    return {"passage": 1, "topic": "Limits", "question": "What stops endless loops?",
            "options": ["A step limit", "More tokens", "A new key", "A longer prompt"], "correct": 0,
            "explanation": "The limit ends the run.", "quote": "maximum number of steps stops endless loops", **changes}


def quiz(*questions):
    return "submit_quiz", {"reason": "Start here.", "questions": list(questions)}


SEARCH = "search_material", {"query": "endless loops"}


def run(store, script, **options):
    llm = FakeLLM(script=script, **options)
    return Coach(llm, store, 1, count=1).make_quiz(), llm


def test_quiz_is_saved_with_the_right_answer(store):
    result, _ = run(store, [("get_progress", {}), SEARCH, quiz(question())])
    saved = store.question(result["question_ids"][0])
    assert saved["options"][saved["correct"]] == "A step limit"


@pytest.mark.parametrize("bad", [
    {"quote": "this was never written"}, {"options": ["a", "a", "b", "c"]}, {"options": ["a b", "A  b.", "c", "d"]}, {"options": ["a", "b"]},
    {"correct": 4}, {"passage": 77}, {"topic": ""}, {"review_of": 55},
    {"options": 5}, {"options": [1, 2, 3, 4]}, {"passage": [1]}, {"correct": "0"}, {"question": None},
    {"quote": ["maximum", "number", "of"]}, {"quote": {"a": 1}}])
def test_bad_quiz_is_sent_back_and_fixed(store, bad):
    result, llm = run(store, [SEARCH, quiz(question(**bad)), quiz(question())])
    assert len(result["question_ids"]) == 1
    assert llm.replies[-1][0][1]["problems"]


def test_passage_must_be_read_first(store):
    _, llm = run(store, [quiz(question()), SEARCH, quiz(question())])
    assert "search_material" in llm.replies[0][0][1]["problems"][0]


def test_mistake_must_be_reviewed_and_then_closes(store):
    first = run(store, [SEARCH, quiz(question())])[0]["question_ids"][0]
    right = store.question(first)["correct"]
    assert store.answer(first, (right + 1) % 4) is False
    assert [m["id"] for m in store.progress(1)["mistakes"]] == [first]

    result, llm = run(store, [SEARCH, quiz(question()), quiz(question(review_of=first)),
                                 quiz(question(review_of=first, question="Why does the agent end?"))])
    assert any("review an open mistake" in p for p in llm.replies[1][0][1]["problems"])
    assert "already asked" in llm.replies[2][0][1]["problems"][0]

    second = result["question_ids"][0]
    assert store.answer(second, store.question(second)["correct"]) is True
    progress = store.progress(1)
    assert progress["mistakes"] == [] and [k["id"] for k in progress["known"]] == [first]


def test_agent_stops_at_the_limit(store):
    llm = FakeLLM(script=[SEARCH])
    with pytest.raises(LLMError):
        Coach(llm, store, 1).make_quiz()
    assert len(llm.replies) == MAX_STEPS - 1  # nobody would read a reply after the last step


def test_busy_model_moves_to_the_next(store):
    result, llm = run(store, [SEARCH, quiz(question())], busy=("model-a",))
    assert result["question_ids"] and llm.used == ["model-a", "model-b"]
    with pytest.raises(LLMBusy):
        run(store, [SEARCH], busy=("model-a", "model-b"))


def test_agent_sees_what_was_already_asked(store):
    run(store, [SEARCH, quiz(question())])
    _, llm = run(store, [("get_progress", {}), SEARCH, quiz(question(question="What ends a run?"))])
    assert llm.replies[0][0][1]["already_asked"] == ["What stops endless loops?"]


@pytest.mark.parametrize("questions", [None, "text", ["text"], [None]])
def test_quiz_with_the_wrong_shape_is_sent_back(store, questions):
    _, llm = run(store, [SEARCH, ("submit_quiz", {"questions": questions}), quiz(question())])
    assert llm.replies[1][0][1]["problems"] == ["questions must be a list of objects"]


def test_the_same_question_twice_in_one_quiz_is_rejected(store):
    llm = FakeLLM(script=[SEARCH, quiz(question(), question(question="what stops endless loops")),
                          quiz(question(), question(question="Why does a run end?"))])
    result = Coach(llm, store, 1, count=2).make_quiz()
    assert "already asked" in llm.replies[1][0][1]["problems"][0]
    assert len(result["question_ids"]) == 2


def test_the_saved_quote_is_the_sentence_from_the_source(store):
    result, _ = run(store, [SEARCH, quiz(question(quote="NUMBER of steps stops"))])
    assert store.question(result["question_ids"][0])["quote"] == "A maximum number of steps stops endless loops in an agent."


class ManyCalls(FakeLLM):
    """Every turn of this model has several calls."""
    def conversation(self, model, system, tools):
        conversation = super().conversation(model, system, tools)
        conversation._next = lambda results: [ToolCall(*call) for call in self.script[min(len(self.replies), len(self.script) - 1)]]
        return conversation


def test_search_and_submit_in_one_turn_is_sent_back(store):
    llm = ManyCalls(script=[[SEARCH, quiz(question())], [quiz(question())]])
    assert Coach(llm, store, 1, count=1).make_quiz()["question_ids"]
    assert "search_material" in llm.replies[0][1][1]["problems"][0]


def test_searches_have_a_limit(store):
    llm = ManyCalls(script=[[SEARCH] * (MAX_SEARCHES + 1), [quiz(question())]])
    Coach(llm, store, 1, count=1).make_quiz()
    assert "error" in llm.replies[0][-1][1] and "error" not in llm.replies[0][-2][1]
