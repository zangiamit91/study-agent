# Study Agent

Study Agent helps you learn from your own material. It answers questions with exact quotes from the source, and an AI coach writes quizzes that return to your mistakes.

![The practice screen: the steps the agent took, a checked question and its source](docs/practise.png)

## The problem

After a lecture or a long article it is hard to know what you really understood. A general chatbot can explain the subject, but it may invent facts, it does not show where an answer came from, and it does not plan your practice around what you got wrong.

## What it does

- **Ask.** You get a short answer with quotes. Each quote names its place: a page, a range of paragraphs, or a time range in a video. If the material has no answer, the app says so.
- **Practise.** An agent checks your progress, searches the material and writes a multiple-choice quiz.
- **Progress.** A wrong answer stays open until you answer a new question about the same idea correctly. Two questions are about the same idea when the same sentence of the source proves both answers.

It reads PDF, Markdown and text files, and also source files made by Research Agent (see below).

## Run it

You need [uv](https://docs.astral.sh/uv/) and a free [Gemini API key](https://aistudio.google.com/apikey).

```
uv sync
copy .env.example .env        (Mac and Linux: cp .env.example .env)
uv run streamlit run app.py --server.address localhost
```

The last part keeps the app on your computer only. Without it, other devices in your network can open it.

Put your key in `.env`, then press **Add the sample text** to try the app at once.

To put it online for other people, see [docs/deploy.md](docs/deploy.md).

## How it works

```
file -> chunks with a location -> embeddings -> database
                                                  |
question -> embedding -> 5 closest chunks -> Gemini -> quotes checked in code -> answer
                                                  |
progress -> agent (get_progress, search_material, submit_quiz) -> quiz checked in code -> answers saved
```

| File | Job |
|---|---|
| `study_agent/material.py` | Cuts a file into chunks and keeps the location of each one |
| `study_agent/store.py` | The database: material, questions, answers, open mistakes. SQLite on your computer, Postgres online |
| `study_agent/ask.py` | RAG: search, answer, quote check |
| `study_agent/coach.py` | The agent, its three tools and its limits |
| `study_agent/llm.py` | The only file that talks to Gemini |
| `app.py` | The Streamlit screen |

### Why this is an agent

The code does not decide what to ask about. The model reads the learner's progress, chooses what to search for, reads the results and writes the quiz. When the code rejects the quiz, the model gets the list of problems and fixes them. The screen shows these steps under "What the agent did".

### Guardrails

- The words of a quote must appear in the cited chunk, in the same order (at least three words; numbers, a minus right before a number and comparison signs must match, other punctuation is ignored). The screen then shows the sentence from the source, not the model's copy. An answer with no valid quote is not shown.
- The agent may only use passages that it really read, and must review at least one open mistake if there is one.
- A review question must have a quote from the same sentence as the mistake, either the whole sentence or words that are only in it. If it does not, the quiz goes back to the agent with that sentence.
- A question with the same words as an earlier one is rejected, also inside one quiz.
- The agent stops after 8 steps, and gets at most 15 searches. If a model is overloaded, the next one starts again.
- Answers are graded by code, not by the model.
- Online, every visitor gets a private link and sees only their own material. There are daily limits, because all visitors share one free quota.

## Choices

- **Gemini free tier.** The app costs nothing to run. The free quota is small and models are sometimes overloaded, so the app tries the next model in a list.
- **NumPy, no vector database.** One learner has hundreds of chunks, not millions, so comparing all of them is fast.
- **SQLite on your computer, Postgres online.** A local file needs no server. An online server may lose its files, so there the same SQL runs on a managed database.
- **"Same idea" means "same sentence".** The quotes are already checked in code, so this rule needs no second model and gives the same result every time. It is strict: two sentences that say the same thing count as two ideas. Lines of a list without full stops count as one sentence, and so does a sentence that is followed by a small letter.
- **A private link, no accounts.** It keeps visitors apart without passwords to store.
- **No agent framework.** The agent loop is about 30 lines, so every step can be read and explained.

## Tests and evaluation

```
uv run pytest                                  offline, with a fake model
uv run python -m evals.run --answers --coach   live, uses Gemini
```

Results on 31 December 2026, with 29 fixed questions in English and Hebrew. 11 of them have no answer in the text. The texts are the sample (6 passages) and a chapter of the Python documentation (57 passages).

| Check | Sample | Python chapter |
|---|---|---|
| Search: the right passage is in first place | 7 of 8 | 8 of 10 |
| Search: the right passage is in the first five, which the model reads | 8 of 8 | 10 of 10 |
| Answered, with a quote that contains the expected words | 8 of 8 | 10 of 10 |
| Refused, when the text has no answer | 5 of 5 | 6 of 6 |

The coach check gives a wrong answer on purpose and looks at the next quiz. The last three runs had 12 rounds: 10 times the review question was proved by the same sentence and closed the mistake, once the agent did not finish a valid quiz, and once Gemini's free quota ran out. After the failure the instruction to the agent was made simpler: copy the whole sentence. The last 4 of the 12 ran after that change: 3 passed, and 1 was the one without quota.

When Gemini is busy, the evaluation waits a minute and tries that question once more. A wrong answer is never tried again. These are small numbers: they show that the parts work together, not how good the app is on every document.

## Known limits

- The quote check proves that the words are in the source. It does not prove that the model understood them correctly, or that a quiz question is a good one. For a review question the code checks the proof, not the question itself: the model may only change the words of the old question, or ask something that the sentence does not answer. Both happened in the evaluation.
- Ask works for specific questions. The model sees only the 5 closest chunks, so a question about a whole long video ("What is it about?") may be refused or answered from one part only.
- The free Gemini quota is 100 passages a minute, so a long file waits between parts.
- Two sections with the same heading get the same place name. The quote shows which one it is.
- Scanned PDF files need OCR first.
- Material and questions are sent to Google Gemini. Do not add private documents. On your computer, the text, questions and answers are stored in `data/`. Online, they are stored in the site's database.
- Online, whoever has a learner's private link sees that learner's material. Use only a link that the site made for you.

## What existed before, and what is new

Before this project I had Research Agent, a separate tool that collects videos and articles and writes a summary with links to the source. Study Agent does not include its code. It can read the source files that Research Agent saves (`_work/extract/*.json`).

Everything in this repository is new: the search, the answers with checked quotes, the quiz agent, the memory of mistakes, the screen and the tests. The long test text, `evals/python-compound-statements.txt`, is a chapter of the Python documentation (license: `evals/PYTHON_LICENSE.txt`).

The requirements are in [docs/spec.md](docs/spec.md).
