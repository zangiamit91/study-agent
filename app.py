"""The screen. Run with: uv run streamlit run app.py --server.address localhost"""
from __future__ import annotations

import os
import re
import secrets
from pathlib import Path

import streamlit as st

from study_agent.ask import ask
from study_agent.coach import Coach
from study_agent.llm import Gemini, LLMError, load_env
from study_agent.material import MaterialError, load
from study_agent.store import Store

ROOT = Path(__file__).parent
SAMPLE = ROOT / "samples" / "how-rag-works.md"
# Limits of the public site. The free Gemini quota is shared by all visitors.
MAX_CHUNKS = 40        # in one uploaded file
MAX_TEXT = 60_000      # characters in one uploaded file, with the names of the places
USES_PER_LEARNER = 30  # a day
USES_FOR_ALL = 300     # a day


@st.cache_resource
def get_llm() -> Gemini:
    return Gemini()


def is_public() -> bool:
    """The public site has a database address. On your own computer there is none."""
    return bool(os.environ.get("DATABASE_URL"))


def get_store() -> Store:
    """On your computer: one file, one learner. On the public site every visitor is separate."""
    if not is_public():
        return Store(ROOT / os.environ.get("STUDY_DB", "data/memory.db"))
    if not re.fullmatch(r"[A-Za-z0-9_-]{22}", st.query_params.get("learner", "")):  # a new visitor gets a private link
        st.query_params["learner"] = secrets.token_urlsafe(16)
    return Store(os.environ["DATABASE_URL"], st.query_params["learner"])


def may_use_model(store: Store) -> bool:
    if not is_public() or store.use(USES_PER_LEARNER, USES_FOR_ALL):
        return True
    st.error("The daily limit of this free site is reached. Please come back tomorrow.")
    return False


def safe(text: str) -> str:
    """Show model and document text as text: no hidden links, no remote images. A plain web address may still be a link."""
    for mark in "\\`*_[]<>#$~|":
        text = text.replace(mark, "\\" + mark)
    return text


def add_material(store: Store, name: str, data: bytes) -> None:
    try:
        material = load(name, data)
        material_id = store.find_material(material)
        if material_id is None:
            size = len(material.title) + sum(len(c.where + c.url + c.text) for c in material.chunks)
            if is_public() and (len(material.chunks) > MAX_CHUNKS or size > MAX_TEXT):
                raise MaterialError(f"This file is too long: {len(material.chunks)} passages, {size:,} characters. "
                                    f"The public site takes up to {MAX_CHUNKS} passages and {MAX_TEXT:,} characters.")
            if not may_use_model(store):
                return
            with st.spinner(f"Reading {len(material.chunks)} passages (about a minute for every 100)"):
                material_id = store.add_material(material, get_llm().embed([c.text for c in material.chunks]))
    except (MaterialError, LLMError) as error:
        st.error(str(error))
        return
    st.session_state["material"] = material_id
    st.rerun()


def show_source(place: str, url: str, quote: str) -> None:
    label = f"[{safe(place)}]({url})" if url else f"**{safe(place)}**"
    st.markdown(f"{label}: “{safe(quote)}”")


def ask_tab(store: Store, material_id: int) -> None:
    with st.form("ask"):
        question = st.text_input("Your question about the material", max_chars=500)
        sent = st.form_submit_button("Ask", type="primary")
    if sent and question.strip() and may_use_model(store):
        try:
            with st.spinner("Looking for the answer"):
                st.session_state["answer"] = material_id, question, ask(get_llm(), store.chunks(material_id), question)
        except LLMError as error:
            st.session_state.pop("answer", None)
            st.error(str(error))
    saved_for, question, result = st.session_state.get("answer", (None, "", {}))
    if saved_for != material_id:
        return
    st.subheader(safe(question))
    if not result["found"]:
        st.warning("The answer was not found in this material.")
        return
    st.markdown(safe(result["answer"]))
    st.markdown("**Sources**")
    for citation in result["citations"]:
        show_source(**citation)


def practise_tab(store: Store, material_id: int) -> None:
    quizzes = st.session_state.setdefault("quizzes", {})  # one for each material
    left, right = st.columns(2)
    language = left.selectbox("Question language", ["Hebrew", "English"])
    count = right.selectbox("Questions", [3, 4, 5], index=1)
    if st.button("New quiz", type="primary") and may_use_model(store):
        try:
            coach = Coach(get_llm(), store, material_id, count=count, language=language)
            with st.spinner("The coach is choosing what to practise"):
                quizzes[material_id] = {**coach.make_quiz(), "log": coach.log, "answered": {}}
        except LLMError as error:
            st.error(str(error))
    quiz = quizzes.get(material_id)
    if not quiz:
        return
    st.info(safe(quiz["reason"]))
    with st.expander("What the agent did"):
        for line in quiz["log"]:
            st.markdown(f"- {safe(line)}")
    for number, question_id in enumerate(quiz["question_ids"], 1):
        show_question(store, quiz, number, question_id)


def show_question(store: Store, quiz: dict, number: int, question_id: int) -> None:
    q = store.question(question_id)
    chosen = quiz["answered"].get(question_id)
    with st.container(border=True):
        st.markdown(f"**{number}. {safe(q['question'])}**")
        choice = st.radio("Answer", range(4), index=chosen, format_func=lambda i: safe(q["options"][i]),
                          key=f"choice-{question_id}", disabled=chosen is not None, label_visibility="collapsed")
        if chosen is None:
            if st.button("Check", key=f"check-{question_id}", disabled=choice is None):
                store.answer(question_id, choice)
                quiz["answered"][question_id] = choice
                st.rerun()
            return
        if chosen == q["correct"]:
            st.success("Correct")
        else:
            st.error(f"Not quite. The answer: {safe(q['options'][q['correct']])}")
        st.markdown(safe(q["explanation"]))
        show_source(q["place"], q["url"], q["quote"])


def progress_tab(store: Store, material_id: int) -> None:
    progress = store.progress(material_id)
    left, right = st.columns(2)
    left.metric("Known", len(progress["known"]))
    right.metric("To review", len(progress["mistakes"]))
    for item in progress["mistakes"]:
        st.markdown(f"- {safe(item['question'])} ({safe(item['topic'])})")
    if progress["mistakes"]:
        st.caption("The next quiz will include at least one of these. A mistake closes when you answer a new question "
                   "that is proved by the same sentence of the source.")
    elif not progress["known"]:
        st.caption("Answer a quiz to see your progress.")


def main() -> None:
    load_env(ROOT / ".env")
    st.set_page_config(page_title="Study Agent", page_icon="📘")
    # Hebrew and English lines each get their own natural direction.
    st.html("<style>[data-testid=stMarkdownContainer] :is(p,li,h3){unicode-bidi:plaintext;text-align:start}"
            "input{unicode-bidi:plaintext}</style>")
    store = get_store()
    st.title("Study Agent")
    materials = {m["id"]: m["title"] for m in store.materials()}
    with st.sidebar:
        picker = st.container()  # filled last: Streamlit forbids changing a widget's value after it is drawn
        upload = st.file_uploader("Add material", type=["pdf", "md", "txt", "json"])
        if upload and st.button("Add this file", type="primary"):
            add_material(store, upload.name, upload.getvalue())
        if st.button("Add the sample text"):
            add_material(store, SAMPLE.name, SAMPLE.read_bytes())
        if materials:
            picker.selectbox("Material", list(materials), format_func=materials.get, key="material")
        st.caption("Material and questions are sent to Google Gemini. Do not add private documents.")
        if is_public():
            st.caption("The address of this page is your private link. Save it to return to your progress, "
                       "and do not share it: whoever has it sees your material.")
    if not materials:
        st.write("Add a file, or start with the sample text.")
        return
    material_id = st.session_state["material"]
    if material_id not in materials:  # never show an id that is not in this learner's own list
        st.stop()
    tabs = st.tabs(["Ask", "Practise", "Progress"])
    for tab, show in zip(tabs, (ask_tab, practise_tab, progress_tab), strict=True):
        with tab:
            show(store, material_id)


main()
