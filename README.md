# RAG Movie Q&A playground

A tiny RAG app (LangChain + FAISS + Gemini or OpenAI over `data/movies_wikipedia.txt`) to practise testing with deepeval.

## Run

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
export GOOGLE_API_KEY=...                            # Windows: set GOOGLE_API_KEY=...
uvicorn app:app --reload
```

Get a free Gemini key at https://aistudio.google.com/apikey (no billing needed for the free tier).

Open http://127.0.0.1:8000, type a question, see the answer and the retrieved chunks.

- Offline / no key: `RAG_FAKE_LLM=1 uvicorn app:app` (fake embeddings, answer echoes a chunk; retrieval is random, so answers are often wrong on purpose).
- Change model: `GEMINI_MODEL=gemini-3.8-flash` (default `gemini-3.5-flash-lite`).
- Quick CLI check: `python rag.py "When was Titanic released?"`
- deepeval run of the 3 sample questions: `python eval_movies.py`
- deepeval tests against the running app: `deepeval test run tests/test_deepeval_ask.py`

## Provider settings

Everything is chosen by env vars; the defaults are all on Gemini's free tier.

| What | Env var | Default |
|---|---|---|
| App provider | `LLM_PROVIDER` | `gemini` (or `openai`) |
| App chat model | `GEMINI_MODEL` / `OPENAI_MODEL` | `gemini-3.5-flash-lite` / `gpt-5-mini` |
| Embeddings | `GEMINI_EMBED_MODEL` / `OPENAI_EMBED_MODEL` | `gemini-embedding-001` / `text-embedding-3-small` |
| deepeval judge provider | `JUDGE_PROVIDER` | same as `LLM_PROVIDER` |
| deepeval judge model | `JUDGE_MODEL` | `gemini-3.8-flash` / deepeval's OpenAI default |
| Keys | `GOOGLE_API_KEY` (or `GEMINI_API_KEY`), `OPENAI_API_KEY` | |

Back to OpenAI: `LLM_PROVIDER=openai OPENAI_API_KEY=sk-... uvicorn app:app`.
Mixing works too, e.g. app on Gemini with an OpenAI judge: `JUDGE_PROVIDER=openai`.

Notes:
- Switching embedding provider rebuilds the FAISS index on startup (it lives in memory), so nothing to migrate.
- The free tier has per-minute request limits. The deepeval test file runs 5 metrics x 3 cases, and each metric makes several judge calls, so you may see 429 errors. If so, rerun, comment out some metrics, or set `JUDGE_MODEL=gemini-3.5-flash-lite` (higher free limits).
- On the free tier Google may use your prompts to improve its products, so keep it to practice data like this.
- The `model` column in the DB records which chat model answered, so runs on different providers stay comparable.

## Endpoint

`POST /api/ask` (alias `POST /ask`) with JSON `{"question": "..."}` plus optional `run_id`, `expected_output`, `source`.
Returns `{"id", "question", "answer", "contexts", "latency_ms"}`. Every call is saved to the SQLite DB (`ragmovie.db`).

## Files

- `rag.py` — the pipeline; `ask(question) -> {"answer", "contexts"}`
- `app.py` — FastAPI server: `/` page, includes `api.py`
- `api.py` — `POST /api/ask` endpoint; `db.py` / `schema.sql` — answer log
- `static/index.html` — the page
- `judge.py` — picks deepeval's judge model (Gemini or OpenAI)
- `eval_movies.py` — fixed copy of `movies.py` (original left untouched)
