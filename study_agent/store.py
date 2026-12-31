"""The memory: the material, the questions and every answer the learner gave.

On your computer it is one SQLite file. On a server it is a Postgres database, because a server may lose its files.
Both run the same SQL; the few differences are in _sql() and _open().
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
from contextlib import closing, contextmanager
from datetime import UTC, datetime
from functools import cache
from pathlib import Path
from threading import RLock

import numpy as np
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from .material import Material

SCHEMA = """
CREATE TABLE IF NOT EXISTS materials (id INTEGER PRIMARY KEY, learner TEXT, title TEXT, url TEXT, hash TEXT,
    UNIQUE (learner, hash));
CREATE TABLE IF NOT EXISTS chunks (id INTEGER PRIMARY KEY, material_id INTEGER REFERENCES materials(id),
    place TEXT, url TEXT, text TEXT, vector BLOB);
CREATE TABLE IF NOT EXISTS questions (id INTEGER PRIMARY KEY, material_id INTEGER REFERENCES materials(id),
    root_id INTEGER, chunk_id INTEGER REFERENCES chunks(id), topic TEXT, question TEXT, options TEXT,
    correct INTEGER, explanation TEXT, quote TEXT);
CREATE TABLE IF NOT EXISTS attempts (id INTEGER PRIMARY KEY, question_id INTEGER REFERENCES questions(id),
    chosen INTEGER, is_correct INTEGER, at TEXT);
CREATE TABLE IF NOT EXISTS uses (id INTEGER PRIMARY KEY, learner TEXT, day TEXT);
"""
# A question that reviews an old mistake shares its root_id. The last answer in that family decides its state.
LAST_ANSWERS = """
SELECT q.root_id, a.is_correct FROM attempts a JOIN questions q ON q.id = a.question_id WHERE a.id IN
    (SELECT MAX(a.id) FROM attempts a JOIN questions q ON q.id = a.question_id WHERE q.material_id = ? GROUP BY q.root_id)
ORDER BY q.root_id
"""

# Visitors are threads of one program. The lock lets only one at a time check something and then write it.
_lock = RLock()


@cache
def _pool(url: str) -> ConnectionPool:
    """Open connections are kept and shared: a new one for every click would be slow. A dead one is replaced."""
    pool = ConnectionPool(url, min_size=0, max_size=5, timeout=20, check=ConnectionPool.check_connection, open=True,
                          kwargs={"row_factory": dict_row, "prepare_threshold": None})
    with pool.connection() as db:
        db.execute(SCHEMA.replace("INTEGER PRIMARY KEY", "BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY")
                   .replace("BLOB", "BYTEA"))
    return pool


class Store:
    def __init__(self, where: str | Path, learner: str = "local"):
        """where: a file for SQLite, or a postgresql:// address. learner: whose material this is."""
        self.where, self.learner = str(where), learner
        self.postgres = self.where.startswith(("postgresql://", "postgres://"))
        if not self.postgres:
            Path(where).parent.mkdir(parents=True, exist_ok=True)
            with self._open() as db:
                db.executescript(SCHEMA)

    @contextmanager
    def _open(self):
        """One transaction: everything inside is saved, or nothing."""
        if self.postgres:
            with _lock:  # the first visitor creates the tables, the others wait
                pool = _pool(self.where)
            with pool.connection() as db:
                yield db
        else:
            with closing(sqlite3.connect(self.where)) as db, db:
                db.row_factory = sqlite3.Row
                db.execute("PRAGMA foreign_keys = ON")
                yield db

    def _sql(self, sql: str) -> str:
        return sql.replace("?", "%s") if self.postgres else sql

    def _read(self, sql: str, *values) -> list[dict]:
        with self._open() as db:
            return [dict(row) for row in db.execute(self._sql(sql), values)]

    def _add(self, db, table: str, **row) -> int:
        sql = f"INSERT INTO {table} ({', '.join(row)}) VALUES ({', '.join('?' * len(row))}) RETURNING id"
        # Postgres does not accept the NUL character, and some PDF files contain it.
        values = [v.replace("\0", "") if isinstance(v, str) else v for v in row.values()]
        return db.execute(self._sql(sql), values).fetchall()[0]["id"]

    # ---- public site
    def use(self, for_learner: int, for_all: int) -> bool:
        """Count one use of the model. False when today's limit is reached, for this learner or for everyone."""
        day = datetime.now(UTC).date().isoformat()
        with _lock:
            used = [row["learner"] for row in self._read("SELECT learner FROM uses WHERE day = ?", day)]
            if len(used) >= for_all or used.count(self.learner) >= for_learner:
                return False
            with self._open() as db:
                self._add(db, "uses", learner=self.learner, day=day)
        return True

    # ---- material
    def find_material(self, material: Material) -> int | None:
        rows = self._read("SELECT id FROM materials WHERE learner = ? AND hash = ?", self.learner, _hash(material))
        return rows[0]["id"] if rows else None

    def add_material(self, material: Material, vectors: np.ndarray) -> int:
        if len(vectors) != len(material.chunks):
            raise ValueError("every chunk needs exactly one vector")
        with _lock, self._open() as db:
            same = db.execute(self._sql("SELECT id FROM materials WHERE learner = ? AND hash = ?"),
                              (self.learner, _hash(material))).fetchall()
            if same:  # added a moment ago in another window
                return same[0]["id"]
            new_id = self._add(db, "materials", learner=self.learner, title=material.title, url=material.url,
                               hash=_hash(material))
            for c, vector in zip(material.chunks, vectors, strict=True):
                self._add(db, "chunks", material_id=new_id, place=c.where, url=c.url, text=c.text,
                          vector=vector.astype(np.float32).tobytes())
        return new_id

    def materials(self) -> list[dict]:
        return self._read("SELECT id, title, url FROM materials WHERE learner = ? ORDER BY id DESC", self.learner)

    def chunks(self, material_id: int) -> list[dict]:
        rows = self._read("SELECT * FROM chunks WHERE material_id = ? ORDER BY id", material_id)
        for row in rows:
            row["vector"] = np.frombuffer(row["vector"], dtype=np.float32)
        return rows

    # ---- practice
    def add_question(self, material_id: int, q: dict) -> int:
        with self._open() as db:
            new_id = self._add(db, "questions", material_id=material_id, chunk_id=q["chunk_id"], topic=q["topic"],
                               question=q["question"], options=json.dumps(q["options"], ensure_ascii=False),
                               correct=q["correct"], explanation=q["explanation"], quote=q["quote"])
            db.execute(self._sql("UPDATE questions SET root_id = ? WHERE id = ?"), (q.get("review_of") or new_id, new_id))
        return new_id

    def question(self, question_id: int) -> dict:
        row = self._read("SELECT q.*, c.place, c.url FROM questions q JOIN chunks c ON c.id = q.chunk_id"
                         " WHERE q.id = ?", question_id)[0]
        row["options"] = json.loads(row["options"])
        return row

    def answer(self, question_id: int, chosen: int) -> bool:
        """Save the answer. Only the first one counts: after it the learner has seen the solution."""
        is_correct = chosen == self.question(question_id)["correct"]
        with _lock:
            first = self._read("SELECT is_correct FROM attempts WHERE question_id = ?", question_id)
            if first:
                return bool(first[0]["is_correct"])
            with self._open() as db:
                self._add(db, "attempts", question_id=question_id, chosen=chosen, is_correct=int(is_correct),
                          at=datetime.now(UTC).isoformat(timespec="seconds"))
        return is_correct

    def progress(self, material_id: int) -> dict:
        """What is known, and which mistakes are still open."""
        last = self._read(LAST_ANSWERS, material_id)
        roots = {q["id"]: q for q in self._read(
            "SELECT id, topic, question, chunk_id, quote FROM questions WHERE material_id = ? ORDER BY id", material_id)}
        def pick(correct: int) -> list[dict]:
            return [roots[row["root_id"]] for row in last if row["is_correct"] == correct]
        return {"known": pick(1), "mistakes": pick(0), "asked": [q["question"] for q in roots.values()]}


def _hash(material: Material) -> str:
    return hashlib.sha256("\n".join([material.title, *(f"{c.where}\n{c.url}\n{c.text}" for c in material.chunks)]).encode()).hexdigest()
