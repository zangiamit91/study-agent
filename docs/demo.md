# Demo, about 3 minutes

## Before

1. Open https://study-agent-quiz.streamlit.app ten minutes early. It sleeps when nobody uses it.
2. Press **Add the sample text**.
3. Ask one question to check that Gemini answers.
4. Zoom the browser to 125% and hide the address bar if you can: the address is your private link.
5. Keep the pictures in `docs/demo/` open in another window as a backup.

## Script

The full path was tried on the live site on 31 December 2026. An answer took 3 to 6 seconds and a quiz took about 20. Talk during the wait.

| Time | Do | Say |
|---|---|---|
| 0:00 | Show the Ask screen | A chatbot can invent an answer, and it does not plan practice around my mistakes |
| 0:20 | Ask: `What stops an agent from running forever?` | The search finds 5 passages, the model answers, the code checks the quote. Here is the sentence and its place |
| 0:45 | Ask: `What is the capital of France?` | The model surely knows this one. The material does not say it, so the app says "not found" |
| 1:00 | Practise, press **New quiz** | The agent now reads my progress and chooses what to search for |
| 1:25 | Open **What the agent did** | These are its real steps. If a quiz breaks a rule, the code sends it back and the agent fixes it |
| 1:40 | Choose a wrong answer, press **Check** | The code grades it, not the model. I see the right answer and the sentence that proves it |
| 1:55 | Open **Progress** | The mistake is saved, under "To review" |
| 2:05 | Practise, press **New quiz** | The agent must return to this mistake |
| 2:30 | Find the question on the same idea, answer it correctly | A new question, proved by the same sentence |
| 2:45 | Open **Progress** | "To review" is 0. The mistake is closed |

The quiz is written live, so the questions are different every time. The review question is not always the first one.

## If something fails

- Gemini is busy or the quota is used up: show the pictures in `docs/demo/`, in order from 1 to 7.
- The review question does not come, or the quiz fails: say it openly. In the last evaluation this worked in 10 of 12 rounds.

## Questions to prepare for

**Why is this an agent and not just a prompt?**
The code does not decide what to ask about. The model gets three tools, reads my progress, chooses what to search for, and fixes the quiz when the code rejects it. (`study_agent/coach.py`)

**What happens when the model invents a quote?**
The code looks for the words in the passage, in the same order. If they are not there, the quote is thrown away. An answer with no valid quote is not shown. (`study_agent/ask.py`)

**What exactly is "the same idea", and who checks it?**
Two questions are about the same idea when the same sentence in the source proves both answers. The code checks it. It is strict: two sentences that say the same thing count as two ideas.

**Why is there no vector database?**
One learner has hundreds of passages, not millions. NumPy compares all of them fast enough.

**Why are there two databases, and how are visitors kept apart?**
On my computer a SQLite file is enough. The online server may lose its files, so there the data is in Postgres. Every visitor gets a private link, and the app lists and opens only the material that belongs to that link. (`study_agent/store.py`)

**What was here before, and what is new?**
Before this I had Research Agent, a separate tool that collects sources. This app can read its files but has none of its code. Everything in this repository is new.

**How was it checked?**
The requirements are in `docs/spec.md`. The code was checked with offline tests, 29 fixed questions with the real model, and a full run on the live site.
