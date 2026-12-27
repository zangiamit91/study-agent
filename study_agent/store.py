"""The memory: one SQLite file with the material, the questions and every answer the learner gave."""
from __future__ import annotations

import hashlib
import json
import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from .material import Material

SCHEMA = """
CREATE TABLE IF NOT EXISTS materials (id INTEGER PRIMARY KEY, title TEXT, url TEXT, hash TEXT UNIQUE);
CREATE TABLE IF NOT EXISTS chunks (id INTEGER PRIMARY KEY, material_id INTEGER REFERENCES materials(id),
    place TEXT, url TEXT, text TEXT, vector BLOB);
CREATE TABLE IF NOT EXISTS questions (id INTEGER PRIMARY KEY, material_id INTEGER REFERENCES materials(id),
    root_id INTEGER, chunk_id INTEGER REFERENCES chunks(id), topic TEXT, question TEXT, options TEXT,
    correct INTEGER, explanation TEXT, quote TEXT);
CREATE TABLE IF NOT EXISTS attempts (id INTEGER PRIMARY KEY, question_id INTEGER REFERENCES questions(id),
    chosen INTEGER, is_correct INTEGER, at TEXT);
"""
# A question that reviews an old mistake shares its root_id. The last answer in that family decides its state.
LAST_ANSWERS = """
SELECT q.root_id, a.is_correct, MAX(a.id) FROM attempts a JOIN questions q ON q.id = a.question_id
WHERE q.material_id = ? GROUP BY q.root_id
"""


class Store:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._open()) as db, db:
            db.executescript(SCHEMA)

    def _open(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys = ON")
        return db

    def _read(self, sql: str, *values) -> list[dict]:
        with closing(self._open()) as db:
            return [dict(row) for row in db.execute(sql, values)]

    # ---- material
    def find_material(self, material: Material) -> int | None:
        rows = self._read("SELECT id FROM materials WHERE hash = ?", _hash(material))
        return rows[0]["id"] if rows else None

    def add_material(self, material: Material, vectors: np.ndarray) -> int:
        if len(vectors) != len(material.chunks):
            raise ValueError("every chunk needs exactly one vector")
        with closing(self._open()) as db, db:  # one transaction: all of the material is saved, or none of it
            new_id = db.execute("INSERT INTO materials (title, url, hash) VALUES (?, ?, ?)",
                                (material.title, material.url, _hash(material))).lastrowid
            db.executemany(
                "INSERT INTO chunks (material_id, place, url, text, vector) VALUES (?, ?, ?, ?, ?)",
                [(new_id, c.where, c.url, c.text, v.astype(np.float32).tobytes())
                 for c, v in zip(material.chunks, vectors, strict=True)])
        return new_id

    def materials(self) -> list[dict]:
        return self._read("SELECT id, title, url FROM materials ORDER BY id DESC")

    def chunks(self, material_id: int) -> list[dict]:
        rows = self._read("SELECT * FROM chunks WHERE material_id = ? ORDER BY id", material_id)
        for row in rows:
            row["vector"] = np.frombuffer(row["vector"], dtype=np.float32)
        return rows

    # ---- practice
    def add_question(self, material_id: int, q: dict) -> int:
        with closing(self._open()) as db, db:
            new_id = db.execute(
                "INSERT INTO questions (material_id, chunk_id, topic, question, options, correct, explanation, quote)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (material_id, q["chunk_id"], q["topic"], q["question"], json.dumps(q["options"], ensure_ascii=False),
                 q["correct"], q["explanation"], q["quote"])).lastrowid
            db.execute("UPDATE questions SET root_id = ? WHERE id = ?", (q.get("review_of") or new_id, new_id))
        return new_id

    def question(self, question_id: int) -> dict:
        row = self._read("SELECT q.*, c.place, c.url FROM questions q JOIN chunks c ON c.id = q.chunk_id"
                         " WHERE q.id = ?", question_id)[0]
        row["options"] = json.loads(row["options"])
        return row

    def answer(self, question_id: int, chosen: int) -> bool:
        is_correct = chosen == self.question(question_id)["correct"]
        with closing(self._open()) as db, db:
            db.execute("INSERT INTO attempts (question_id, chosen, is_correct, at) VALUES (?, ?, ?, ?)",
                       (question_id, chosen, int(is_correct), datetime.now(UTC).isoformat(timespec="seconds")))
        return is_correct

    def progress(self, material_id: int) -> dict:
        """What is known, and which mistakes are still open."""
        last = self._read(LAST_ANSWERS, material_id)
        roots = {q["id"]: q for q in self._read(
            "SELECT id, topic, question, chunk_id FROM questions WHERE material_id = ?", material_id)}
        def pick(correct: int) -> list[dict]:
            return [roots[row["root_id"]] for row in last if row["is_correct"] == correct]
        return {"known": pick(1), "mistakes": pick(0), "asked": [q["question"] for q in roots.values()]}


def _hash(material: Material) -> str:
    return hashlib.sha256("\n".join([material.title, *(f"{c.where}\n{c.url}\n{c.text}" for c in material.chunks)]).encode()).hexdigest()
