"""SQLite answer log for the RAG Movie App.

Simple API (used by api.py / app.py):
    from db import init_db, record_answer
    init_db()
    row_id = record_answer(question, answer, contexts, latency_ms=812.4, source="api")

Full API:
    store = AnswerStore()                 # creates ragmovie.db (or $DB_PATH) and tables if missing
    answer_id = store.save(question=..., answer=..., model=..., response_time_ms=...,
                           chunks=[{"content": "...", "score": 0.3, "source_doc": "..."}])
    store.get(answer_id)                  # dict incl. "retrieved_chunks" list
    store.list(limit=50, run_id=None)     # newest first
"""
from __future__ import annotations

import os
import sqlite3
from pathlib import Path
from typing import Any, Iterable

HERE = Path(__file__).resolve().parent
DEFAULT_DB_PATH = Path(os.environ.get("DB_PATH", HERE / "ragmovie.db"))
# Same env vars and defaults as rag.py, so the logged model matches what actually ran.
DEFAULT_MODEL = os.environ.get("OPENAI_MODEL", "gpt-5-mini")
DEFAULT_EMBED_MODEL = os.environ.get("OPENAI_EMBED_MODEL", "text-embedding-3-small")
SCHEMA_PATH = HERE / "schema.sql"


class AnswerStore:
    def __init__(self, db_path: str | Path = DEFAULT_DB_PATH):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.executescript(SCHEMA_PATH.read_text())

    def _connect(self) -> sqlite3.Connection:
        # New connection per call: safe for FastAPI/Flask worker threads.
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    def save(
        self,
        *,
        question: str,
        answer: str | None,
        model: str,
        response_time_ms: int | None,
        chunks: Iterable[dict[str, Any]] = (),
        embedding_model: str | None = None,
        top_k: int | None = None,
        source: str = "api",
        run_id: str | None = None,
        expected_output: str | None = None,
        error: str | None = None,
    ) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                """INSERT INTO answers (question, answer, model, embedding_model, top_k,
                       response_time_ms, source, run_id, expected_output, error)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (question, answer, model, embedding_model, top_k,
                 None if response_time_ms is None else int(response_time_ms), source, run_id, expected_output, error),
            )
            answer_id = cur.lastrowid
            conn.executemany(
                """INSERT INTO retrieved_chunks (answer_id, rank, content, score, source_doc)
                   VALUES (?, ?, ?, ?, ?)""",
                [
                    (answer_id, i, c["content"], c.get("score"), c.get("source_doc"))
                    for i, c in enumerate(chunks, start=1)
                ],
            )
        return answer_id

    def get(self, answer_id: int) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM answers WHERE id = ?", (answer_id,)).fetchone()
            if row is None:
                return None
            chunks = conn.execute(
                "SELECT rank, content, score, source_doc FROM retrieved_chunks "
                "WHERE answer_id = ? ORDER BY rank", (answer_id,)
            ).fetchall()
        return {**dict(row), "retrieved_chunks": [dict(c) for c in chunks]}

    def list(self, limit: int = 50, run_id: str | None = None) -> list[dict[str, Any]]:
        sql, args = "SELECT id FROM answers", []
        if run_id is not None:
            sql += " WHERE run_id = ?"
            args.append(run_id)
        sql += " ORDER BY id DESC LIMIT ?"
        args.append(limit)
        with self._connect() as conn:
            ids = [r["id"] for r in conn.execute(sql, args).fetchall()]
        return [self.get(i) for i in ids]


# ---- Simple module-level API agreed with the endpoint thread ----
_store: AnswerStore | None = None


def init_db(db_path: str | Path | None = None) -> AnswerStore:
    """Create tables if missing. Safe to call more than once."""
    global _store
    _store = AnswerStore(db_path or DEFAULT_DB_PATH)
    return _store


def record_answer(
    question: str,
    answer: str | None,
    contexts: list[str],
    latency_ms: float | None = None,
    source: str = "api",
    *,
    model: str = DEFAULT_MODEL,
    scores: list[float] | None = None,
    embedding_model: str | None = None,
    top_k: int | None = None,
    run_id: str | None = None,
    expected_output: str | None = None,
    error: str | None = None,
) -> int:
    """Save one Q&A plus its retrieved chunks. Returns the answers.id row id."""
    store = _store or init_db()
    scores = scores or []
    chunks = [
        {"content": c, "score": scores[i] if i < len(scores) else None,
         "source_doc": "data/movies_wikipedia.txt"}
        for i, c in enumerate(contexts or [])
    ]
    return store.save(
        question=question, answer=answer, model=model,
        response_time_ms=round(latency_ms) if latency_ms is not None else None,
        chunks=chunks, embedding_model=embedding_model or DEFAULT_EMBED_MODEL, top_k=top_k or len(chunks),
        source=source, run_id=run_id, expected_output=expected_output, error=error,
    )
