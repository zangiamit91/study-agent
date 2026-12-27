"""Drives the real screen with the fake model."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import study_agent.llm
from study_agent.store import Store
from tests.fakes import FakeLLM
from tests.test_coach import question, quiz

APP = str(Path(__file__).parent.parent / "app.py")


@pytest.fixture
def app(tmp_path, monkeypatch):
    import streamlit as st
    st.cache_resource.clear()
    monkeypatch.setenv("STUDY_DB", str(tmp_path / "app.db"))

    def submit(results):
        passage = results[0][1]["passages"][0]
        quote = " ".join(passage["text"].split()[:8])
        return quiz(*[question(passage=passage["passage"], quote=quote, question=f"Question {i}?") for i in range(4)])

    fake = FakeLLM({"found": False, "answer": "", "citations": []},
                   script=[("search_material", {"query": "endless loops"}), submit])
    monkeypatch.setattr(study_agent.llm, "Gemini", lambda: fake)
    return AppTest.from_file(APP, default_timeout=30).run()


def button(app, label):
    return next(b for b in app.button if b.label == label)


def test_full_path(app, tmp_path):
    assert not app.exception
    button(app, "Add the sample text").click().run()
    assert not app.exception and app.selectbox(key="material").value == 1

    app.text_input[0].input("Who won the cup?")
    button(app, "Ask").click().run()
    assert "not found" in app.warning[0].value

    button(app, "New quiz").click().run()
    assert not app.exception and len(app.radio) == 4
    store = Store(tmp_path / "app.db")
    wrong = (store.question(1)["correct"] + 1) % 4
    app.radio[0].set_value(wrong).run()
    next(b for b in app.button if b.key == "check-1").click().run()
    assert not app.exception and "Not quite" in app.error[0].value
    assert [m.value for m in app.metric] == ["0", "1"]


def test_a_second_material_becomes_the_selected_one(app):
    button(app, "Add the sample text").click().run()
    app.file_uploader[0].upload("biology.txt", b"Plants use light to make sugar.", "text/plain").run()
    button(app, "Add this file").click().run()
    assert not app.exception
    assert app.selectbox(key="material").value == 2


def test_each_material_keeps_its_quiz_and_answers(app, tmp_path):
    button(app, "Add the sample text").click().run()
    button(app, "New quiz").click().run()
    app.radio[0].set_value(2).run()
    next(b for b in app.button if b.key == "check-1").click().run()
    app.file_uploader[0].upload("biology.txt", b"Plants use light, water and air to make sugar.", "text/plain").run()
    button(app, "Add this file").click().run()
    assert len(app.radio) == 0
    button(app, "New quiz").click().run()
    assert not app.exception and len(app.radio) == 4
    app.selectbox(key="material").set_value(1).run()
    assert not app.exception and app.radio[0].key == "choice-1"
    assert app.radio[0].value == 2 and app.radio[0].disabled
