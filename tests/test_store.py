"""The same tests on both databases. Postgres runs only when TEST_DATABASE_URL points to an empty test database."""
import os
import secrets
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from study_agent.material import load
from study_agent.store import Store

MATERIAL = load("a.md", "# Agents\n\nA limit stops the loop. עברית \0 too.".encode())
VECTORS = np.ones((1, 4), dtype=np.float32)


@pytest.fixture(params=["sqlite", "postgres"])
def store_for(request, tmp_path):
    """A function: learner name -> that learner's store."""
    where, prefix = tmp_path / "t.db", secrets.token_hex(4)
    if request.param == "postgres":
        where = os.environ.get("TEST_DATABASE_URL")
        if not where:
            pytest.skip("TEST_DATABASE_URL is not set")
    return lambda name: Store(where, prefix + name)


def add_question(store, material_id, **changes):
    chunk = store.chunks(material_id)[0]["id"]
    return store.add_question(material_id, {
        "chunk_id": chunk, "topic": "Limits", "question": "Why? 100% ?", "options": ["a", "b", "ג", "d"], "correct": 2,
        "explanation": "Because.", "quote": "A limit stops the loop.", **changes})


def test_material_comes_back_the_same(store_for):
    store = store_for("a")
    material_id = store.add_material(MATERIAL, VECTORS)
    chunk = store.chunks(material_id)[0]
    assert "עברית" in chunk["text"] and "\0" not in chunk["text"]
    assert chunk["vector"].tolist() == [1, 1, 1, 1]
    assert store.find_material(MATERIAL) == material_id


def test_only_the_last_answer_of_a_family_counts(store_for):
    store = store_for("a")
    material_id = store.add_material(MATERIAL, VECTORS)
    first = add_question(store, material_id)
    assert store.question(first)["question"] == "Why? 100% ?" and store.question(first)["options"][2] == "ג"
    assert store.answer(first, 0) is False
    assert store.answer(first, 2) is False  # a second try at the same question does not count
    mistakes = store.progress(material_id)["mistakes"]
    assert [m["id"] for m in mistakes] == [first] and mistakes[0]["quote"] == "A limit stops the loop."
    review = add_question(store, material_id, question="What ends it?", review_of=first)
    assert store.answer(review, 2) is True
    assert store.progress(material_id)["mistakes"] == []
    again = add_question(store, material_id, question="What stops it?", review_of=first)
    assert store.answer(again, 1) is False
    assert [m["id"] for m in store.progress(material_id)["mistakes"]] == [first]


def test_learners_are_separate(store_for):
    one, two = store_for("one"), store_for("two")
    material_id = one.add_material(MATERIAL, VECTORS)
    assert two.materials() == [] and two.find_material(MATERIAL) is None
    assert two.add_material(MATERIAL, VECTORS) != material_id
    assert [m["id"] for m in one.materials()] == [material_id]


def test_half_a_material_is_never_saved(store_for):
    store = store_for("a")
    with pytest.raises(AttributeError):
        store.add_material(MATERIAL, ["not a vector"])
    assert store.materials() == []


def test_daily_limits(store_for):
    one, two = store_for("one"), store_for("two")
    assert [one.use(2, 10**6) for _ in range(3)] == [True, True, False]
    assert two.use(2, 10**6) is True
    assert two.use(2, 3) is False  # the limit for everyone


def test_many_clicks_at_once(store_for):
    store = store_for("a")
    with ThreadPoolExecutor(20) as threads:
        assert sum(threads.map(lambda _: store.use(5, 10**6), range(40))) == 5
        assert len(set(threads.map(lambda _: store.add_material(MATERIAL, VECTORS), range(10)))) == 1
