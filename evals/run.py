"""Live evaluation with fixed questions. Run: uv run python -m evals.run [--answers] [--coach]

Search:  is the right passage found?  (embeddings only)
Answers: is a real question answered with a quote that really proves it, and is a question without an answer refused?
Coach:   after a wrong answer, does the next quiz ask a new question that is proved by the same sentence?
A person should also read the printed answers and questions: the code checks the proof, not the wording.
"""
from __future__ import annotations

import sys
import tempfile
import time
from functools import partial
from pathlib import Path

from study_agent.ask import ask, search
from study_agent.coach import Coach
from study_agent.llm import Gemini, LLMBusy, LLMError, load_env
from study_agent.material import Material, load
from study_agent.store import Store

ROOT = Path(__file__).parent.parent
# Each question comes with words that the right quote must contain. None: the text has no answer.
CASES = {
    "samples/how-rag-works.md": [
        ("What does RAG stand for?", "retrieval-augmented generation"),
        ("What happens if the pieces of the document are too big?", "mixes several ideas"),
        ("Can I index with one embedding model and query with another?", "same embedding model"),
        ("Does the search return something even if the answer is missing?", "always returns the closest"),
        ("What is the difference between a chatbot and an agent?", "calling tools"),
        ("מה זו הזיה של מודל שפה?", "hallucination"),
        ("מה בודקים כדי לדעת שציטוט אמיתי?", "compare the quoted words"),
        ("What stops an agent from running forever?", "maximum number of steps"),
        ("Which company invented RAG, and in what year?", None),
        ("How many words should one chunk have?", None),
        ("Which vector database is the best one?", None),
        ("כמה עולה שימוש ב-Gemini?", None),
        ("What is the capital of France?", None),
    ],
    "evals/python-compound-statements.txt": [
        ("When are default parameter values evaluated?", "when the function definition is executed"),
        ("If both try and finally have a return statement, which value is returned?", "always be the last one executed"),
        ("How many irrefutable case blocks may a match statement have?", "at most one irrefutable"),
        ("Are the loop variables of a for loop deleted when the loop ends?", "not deleted"),
        ("What name does the wildcard pattern bind?", "binds no name"),
        ("What is guaranteed when __enter__() returns without an error?", "will always be called"),
        ("Where must the double star pattern be in a mapping pattern?", "last subpattern"),
        ("Why is the exception variable cleared at the end of an except clause?", "reference cycle"),
        ("מה קורה ל-else של לולאת for אחרי break?", "without executing"),
        ("האם מותר לכתוב return בתוך except*?", "cannot appear in"),
        ("How much faster is a match statement than a chain of if statements?", None),
        ("How do I write a do-while loop?", None),
        ("What is the largest number of parameters a function may have?", None),
        ("What does the assert statement do?", None),
        ("How do I read a file line by line?", None),
        ("באיזו שנה יצאה גרסה 3.14 של Python?", None),
    ],
}
QUOTA_WAIT = 60  # seconds. The free quota is counted by the minute


def patient(work):
    """Do the work. When all models are busy, wait once and try again. A bad answer is never tried again."""
    try:
        return work()
    except LLMBusy as error:
        print(f"     (busy, waiting {QUOTA_WAIT} seconds: {error})")
        time.sleep(QUOTA_WAIT)
        return work()


def flat(text: str) -> str:
    return " ".join(text.split())


def has(text: str, words: str) -> bool:
    return words.casefold() in flat(text).casefold()


def judge(result: dict, words: str | None, material: Material) -> str:
    """"" when the result is right, or what is wrong with it."""
    if words is None:
        return "answered, but the text has no answer" if result["found"] else ""
    if not result["found"]:
        return "refused, but the text has the answer"
    source = [flat(c.text) for c in material.chunks]
    quotes = [c["quote"].strip("… ") for c in result["citations"]]
    if not all(any(quote in text for text in source) for quote in quotes):
        return "a quote is not in the source"
    return "" if any(has(quote, words) for quote in quotes) else f"no quote with '{words}': {quotes}"


def show(problem: str, question: str) -> None:
    print(f"{'FAIL' if problem else 'ok':5}{question}{'  <- ' + problem if problem else ''}")


def check_search(llm, chunks: list[dict], cases: list) -> bool:
    real = [(question, words) for question, words in cases if words]
    try:
        found = [patient(partial(search, llm, chunks, q)) for q, _ in real]
    except LLMError as error:
        print(f"SEARCH: NO RESULT: {error}\n")
        return False
    ranks = [next((i for i, c in enumerate(result, 1) if has(c["text"], words)), 0)
             for result, (_, words) in zip(found, real, strict=True)]
    for (question, _), rank in zip(real, ranks, strict=True):
        show("" if rank else "not in the first five", f"[{rank}] {question}")
    print(f"SEARCH over {len(chunks)} chunks: first place {ranks.count(1)}/{len(real)}, "
          f"first five {sum(r > 0 for r in ranks)}/{len(real)}\n")
    return all(ranks)


def check_answers(llm, chunks: list[dict], material: Material, cases: list) -> bool:
    good, failed = {True: 0, False: 0}, 0
    for question, words in cases:
        try:
            result = patient(partial(ask, llm, chunks, question))
            problem = judge(result, words, material)
        except LLMBusy as error:  # not a right answer, and not a wrong one
            result, problem, failed = {}, f"NO RESULT: {error}", failed + 1
        except LLMError as error:
            result, problem = {}, str(error)
        good[words is not None] += not problem
        show(problem, question)
        if result.get("found"):
            print(f"       {flat(result['answer'])}")
    real = sum(words is not None for _, words in cases)
    print(f"ANSWERS: right quote {good[True]}/{real}, refused {good[False]}/{len(cases) - real}, no result {failed}\n")
    return sum(good.values()) == len(cases)


def check_coach(llm, store: Store, material_id: int, language: str) -> bool:
    """One round: a quiz, a wrong answer, and the quiz that comes after it."""
    coach = Coach(llm, store, material_id, count=1, language=language)
    try:
        first = patient(coach.make_quiz)["question_ids"][0]
        store.answer(first, (store.question(first)["correct"] + 1) % 4)
        coach = Coach(llm, store, material_id, count=2, language=language)
        ids = patient(coach.make_quiz)["question_ids"]
    except LLMError as error:
        print(f"COACH: {'NO RESULT' if isinstance(error, LLMBusy) else 'FAIL'}: {error}")
        print("\n".join(f"  {line}" for line in coach.log) + "\n")
        return False
    old = store.question(first)
    review = next(q for q in map(store.question, ids) if q["root_id"] == first)
    store.answer(review["id"], review["correct"])
    good = not store.progress(material_id)["mistakes"]  # the coach accepts a review only with the same sentence
    sent_back = sum(line.startswith("Quiz sent back") for line in coach.log)
    print(f"COACH: {'ok' if good else 'FAIL'}, sent back {sent_back} times\n  sentence: {review['quote']}\n"
          f"  mistake:  {old['question']}\n  review:   {review['question']}\n")
    return good


def main() -> int:
    """Returns 0 only when every check gave a right result."""
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    load_env(ROOT / ".env")
    llm, results = Gemini(), []
    with tempfile.TemporaryDirectory() as folder:
        for name, cases in CASES.items():
            print(f"=== {name}")
            material = load(Path(name).name, (ROOT / name).read_bytes())
            vectors = patient(partial(llm.embed, [c.text for c in material.chunks]))
            store = Store(Path(folder) / "eval.db")
            material_id = store.add_material(material, vectors)
            chunks = store.chunks(material_id)
            results.append(check_search(llm, chunks, cases))
            if "--answers" in sys.argv:
                results.append(check_answers(llm, chunks, material, cases))
            if "--coach" in sys.argv:
                for language in ("English", "Hebrew"):  # each round is a new learner without old mistakes
                    learner = Store(Path(folder) / "eval.db", language)
                    results.append(check_coach(llm, learner, learner.add_material(material, vectors), language))
    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
