# Study Agent

Study Agent helps you learn from your own material. It answers questions with exact quotes from the source, and an AI coach writes quizzes that return to your mistakes.

![The practice screen: the steps the agent took, a checked question and its source](docs/practise.png)

## The problem

After a lecture or a long article it is hard to know what you really understood. A general chatbot can explain the subject, but it may invent facts, it does not show where an answer came from, and it does not plan your practice around what you got wrong.

## What it does

- **Ask.** You get a short answer with quotes. Each quote names its place: a page, a range of paragraphs, or a time range in a video. If the material has no answer, the app says so.
- **Practise.** An agent checks your progress, searches the material and writes a multiple-choice quiz.
- **Progress.** A wrong answer stays open until you answer a new question about the same idea correctly.

It reads PDF, Markdown and text files, and also source files made by Research Agent (see below).

## Run it

You need [uv](https://docs.astral.sh/uv/) and a free [Gemini API key](https://aistudio.google.com/apikey).

```
uv sync
copy .env.example .env        (Mac and Linux: cp .env.example .env)
uv run streamlit run app.py
```

Put your key in `.env`, then press **Add the sample text** to try the app at once.

## How it works

```
file -> chunks with a location -> embeddings -> SQLite
                                                  |
question -> embedding -> 5 closest chunks -> Gemini -> quotes checked in code -> answer
                                                  |
progress -> agent (get_progress, search_material, submit_quiz) -> quiz checked in code -> answers saved
```

| File | Job |
|---|---|
| `study_agent/material.py` | Cuts a file into chunks and keeps the location of each one |
| `study_agent/store.py` | SQLite: material, questions, answers, open mistakes |
| `study_agent/ask.py` | RAG: search, answer, quote check |
| `study_agent/coach.py` | The agent, its three tools and its limits |
| `study_agent/llm.py` | The only file that talks to Gemini |
| `app.py` | The Streamlit screen |

### Why this is an agent

The code does not decide what to ask about. The model reads the learner's progress, chooses what to search for, reads the results and writes the quiz. When the code rejects the quiz, the model gets the list of problems and fixes them. The screen shows these steps under "What the agent did".

### Guardrails

- The words of a quote must appear in the cited chunk, in the same order (at least three words; numbers, a minus right before a number and comparison signs must match, other punctuation is ignored). The screen then shows the sentence from the source, not the model's copy. An answer with no valid quote is not shown.
- The agent may only use passages that it really read, and must review at least one open mistake if there is one.
- A question with the same words as an earlier one is rejected, also inside one quiz.
- The agent stops after 8 steps, and gets at most 15 searches. If a model is overloaded, the next one starts again.
- Answers are graded by code, not by the model.

## Choices

- **Gemini free tier.** The app costs nothing to run. The free quota is small and models are sometimes overloaded, so the app tries the next model in a list.
- **SQLite and NumPy, no vector database.** One learner has hundreds of chunks, not millions, so comparing all of them is fast and there is no server to run.
- **No agent framework.** The agent loop is about 30 lines, so every step can be read and explained.

## Tests and evaluation

```
uv run pytest                          offline, with a fake model
uv run python -m evals.run --answers   live, uses Gemini
```

Result of the live evaluation on 27 December 2026, on the sample text:

| Check | Result |
|---|---|
| The right section is in first place | 9 of 10 |
| The right section is in the first three | 10 of 10 |
| Questions are answered, or refused when the text has no answer | 6 of 6 |

This is a small test on a short text (6 chunks). It shows that the parts work together. It does not measure quality on large documents.

## Known limits

- The quote check proves that the words are in the source. It does not prove that the model understood them correctly, or that a quiz question is a good one. The code also cannot check that a review question is really about the same idea, or that a reworded question is really new.
- Ask works for specific questions. The model sees only the 5 closest chunks, so a question about a whole long video ("What is it about?") may be refused or answered from one part only.
- The free Gemini quota is 100 passages a minute, so a long file waits between parts.
- Two sections with the same heading get the same place name. The quote shows which one it is.
- Scanned PDF files need OCR first.
- Material and questions are sent to Google Gemini. Do not add private documents. Your files' text, questions and answers are stored on your computer in `data/`.

## What existed before, and what is new

Before this project I had Research Agent, a separate tool that collects videos and articles and writes a summary with links to the source. Study Agent does not include its code. It can read the source files that Research Agent saves (`_work/extract/*.json`).

Everything in this repository is new: the search, the answers with checked quotes, the quiz agent, the memory of mistakes, the screen and the tests.

The requirements are in [docs/spec.md](docs/spec.md).
