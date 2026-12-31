# Specification

**User:** a person who learns alone from lectures, articles and notes.

**Goal:** know what I understood, see where every answer came from, and practise what I got wrong.

## Requirements

| # | Requirement | How it is checked |
|---|---|---|
| 1 | Load PDF, Markdown, text and Research Agent files, and keep the location of every chunk | `tests/test_material.py` |
| 2 | Answer only from the material, with at least one real quote | `tests/test_ask.py`, `evals/run.py` |
| 3 | Say "not found" when the material has no answer | `tests/test_ask.py`, `evals/run.py` |
| 4 | An agent chooses the subjects and writes the quiz with tools | `tests/test_coach.py` |
| 5 | Remember wrong answers and review them in the next quiz. A mistake closes only with a new question that is proved by the same sentence | `tests/test_coach.py`, `evals/run.py` |
| 6 | Reject a quiz with a false quote, repeated options or an unread passage | `tests/test_coach.py` |
| 7 | Keep working when one model is overloaded | `tests/test_llm.py` |
| 8 | The whole path works on the screen | `tests/test_app.py` |
| 9 | Work online with a managed database, and keep visitors apart | `tests/test_store.py`, `tests/test_app.py` |

## Not included

User accounts, open questions graded by a model, and audio or video processing. They are not needed to test the main idea.

## Next ideas

- A review date for every question (spaced repetition).
- A comparison of chunk sizes on long documents.
