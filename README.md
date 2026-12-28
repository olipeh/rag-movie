# RAG Movie Q&A playground

A tiny RAG app (LangChain + FAISS + Gemini or OpenAI over `data/movies_wikipedia.txt`) to practise testing with deepeval.

## Run in GitHub Codespaces (no install needed)

[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/olipeh/rag-movie?quickstart=1)

Students can run everything in the browser. A personal GitHub account includes free Codespaces hours every month.

1. **Get a free Gemini key** at https://aistudio.google.com/apikey.
2. **Click the badge above** (or on the repo page: *Code → Codespaces → Create codespace on main*). On the setup page GitHub asks for `GOOGLE_API_KEY`: paste your key there. It is stored as your own Codespaces secret, never in the code.
   - Already created the codespace without a key? Add it at https://github.com/settings/codespaces (*Codespaces secrets → New secret*, name `GOOGLE_API_KEY`, give it access to this repo), then *Rebuild* or restart the codespace. Or, for one terminal only: `export GOOGLE_API_KEY=...`
3. **Wait for setup** (first start takes a few minutes while `pip install -r requirements.txt` runs).
4. **Start the app** in the terminal:
   ```bash
   uvicorn app:app --host 0.0.0.0 --port 8000
   ```
   A browser tab opens automatically (or open the *Ports* tab and click the globe icon next to port 8000). Ask a question.
5. **Run deepeval** in a second terminal (click `+` in the terminal panel) while the app keeps running:
   ```bash
   deepeval test run tests/test_deepeval_ask.py
   ```
6. **Look at the recorded answers**:
   ```bash
   sqlite3 ragmovie.db "select id, question, answer from answers order by id desc limit 5;"
   ```
   (or `python -c "from db import AnswerStore; print(AnswerStore().list(limit=5))"` if `sqlite3` is missing).

Tips: stop the codespace when you are done (*Codespaces* menu → *Stop current codespace*) so it does not use up your free hours. No key at all? `RAG_FAKE_LLM=1 uvicorn app:app --host 0.0.0.0` runs the app offline (the deepeval judge still needs a key).

## Run locally

Needs **Python 3.11 or newer** (3.12 recommended). Check with `python3 --version`; the macOS built-in Python 3.9 is too old.

```bash
python3.12 -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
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

## Free online demo

`render.yaml` deploys the app to Render's free plan. Steps (in Indonesian), limits and the WordPress embed code: [DEPLOY.md](DEPLOY.md).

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
- `render.yaml` / `requirements-web.txt` — free online demo on Render
- `judge.py` — picks deepeval's judge model (Gemini or OpenAI)
- `eval_movies.py` — fixed copy of `movies.py` (original left untouched)
