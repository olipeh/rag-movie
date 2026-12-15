-- RAG Movie App: answer log (SQLite)
-- One row per question asked, plus one row per chunk the retriever returned for it.

CREATE TABLE IF NOT EXISTS answers (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    question         TEXT    NOT NULL,
    answer           TEXT,                       -- NULL when the call failed
    model            TEXT    NOT NULL,           -- e.g. gpt-4o-mini
    embedding_model  TEXT,                       -- e.g. text-embedding-3-small
    top_k            INTEGER,                    -- retriever k used
    response_time_ms INTEGER,                    -- wall time: retrieval + generation, ms
    source           TEXT    NOT NULL DEFAULT 'api',  -- 'ui' | 'api' | 'test' (guess: handy for filtering deepeval runs)
    run_id           TEXT,                       -- optional tag to group a test run (guess)
    expected_output  TEXT,                       -- optional, filled by test scripts (guess)
    error            TEXT,                       -- exception text if the call failed
    created_at       TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now'))  -- UTC ISO-8601
);

CREATE TABLE IF NOT EXISTS retrieved_chunks (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    answer_id  INTEGER NOT NULL REFERENCES answers(id) ON DELETE CASCADE,
    rank       INTEGER NOT NULL,                 -- 1 = most similar
    content    TEXT    NOT NULL,
    score      REAL,                             -- FAISS L2 distance (lower = closer)
    source_doc TEXT                              -- e.g. data/movies_wikipedia.txt
);

CREATE INDEX IF NOT EXISTS idx_answers_created ON answers(created_at);
CREATE INDEX IF NOT EXISTS idx_answers_run     ON answers(run_id);
CREATE INDEX IF NOT EXISTS idx_chunks_answer   ON retrieved_chunks(answer_id, rank);
