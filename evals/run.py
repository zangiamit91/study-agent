"""Small live evaluation on the sample text. Run: uv run python -m evals.run [--answers]

Search: is the right section in first place, or in the first three?  (embeddings only)
Answers (--answers): are real questions answered, and are questions without an answer refused?
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

from study_agent.ask import ask, search
from study_agent.llm import Gemini, load_env
from study_agent.material import load
from study_agent.store import Store

ROOT = Path(__file__).parent.parent
SEARCH_CASES = [
    ("Why does a model sometimes say false things with confidence?", "Why RAG exists"),
    ("What happens if the pieces of the document are too big?", "Chunking"),
    ("Why save the page number of every piece?", "Chunking"),
    ("Can I index with one embedding model and query with another?", "Embeddings"),
    ("How do we measure that two vectors are close?", "Retrieval"),
    ("Does the search return something even if the answer is missing?", "Retrieval"),
    ("How can we catch an invented quote?", "Checking the answer"),
    ("What is the difference between a chatbot and an agent?", "Agents"),
    ("מה זו הזיה של מודל שפה?", "Why RAG exists"),
    ("למה צריך להגביל את מספר הצעדים?", "Agents"),
]
ANSWER_CASES = [
    ("What does RAG stand for?", True),
    ("מה בודקים כדי לדעת שציטוט אמיתי?", True),
    ("What stops an agent from running forever?", True),
    ("Which company invented RAG, and in what year?", False),
    ("כמה עולה שימוש ב-Gemini?", False),
    ("What is the capital of France?", False),
]


def main() -> int:
    load_env(ROOT / ".env")
    llm = Gemini()
    material = load("how-rag-works.md", (ROOT / "samples" / "how-rag-works.md").read_bytes())
    with tempfile.TemporaryDirectory() as folder:
        store = Store(Path(folder) / "eval.db")
        chunks = store.chunks(store.add_material(material, llm.embed([c.text for c in material.chunks])))
        first = third = 0
        for question, section in SEARCH_CASES:
            places = [c["place"].startswith(section + ",") for c in search(llm, chunks, question, limit=3)]
            first, third = first + places[0], third + any(places)
            print(f"{'1st' if places[0] else 'top3' if any(places) else 'MISS':5} {question}")
        total = len(SEARCH_CASES)
        print(f"Search over {len(chunks)} chunks: first place {first}/{total}, top three {third}/{total}")
        if "--answers" in sys.argv:
            good = 0
            for question, expected in ANSWER_CASES:
                result = ask(llm, chunks, question)
                good += result["found"] is expected
                print(f"{'ok' if result['found'] is expected else 'FAIL':5} found={result['found']} {question}")
            print(f"Answers: {good}/{len(ANSWER_CASES)} as expected")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
