"""POST /ask endpoint for the RAG movie app, shaped for deepeval.

Include it in app.py:
    from api import router as api_router
    app.include_router(api_router)

POST /api/ask (alias: POST /ask)
  request:  {"question": "Who directed Inception?",
             "run_id": "optional tag", "expected_output": "optional"}
  response: {"id": 1, "question": "...", "answer": "...",
             "contexts": ["chunk 1", "chunk 2"], "latency_ms": 812.4}

"contexts" are the retrieved chunks, meant for deepeval's
LLMTestCase(retrieval_context=...) so Faithfulness and the contextual
metrics can score them. "id" is the database row id, or null when
no db.py is available.
"""
import time
from typing import List, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

import rag

try:  # db.py is written by the database thread; the endpoint works without it
    import db
except ImportError:  # pragma: no cover
    db = None

router = APIRouter()
_db_ready = False


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=500, examples=["Who directed the movie Inception?"])
    # Optional, for test scripts: tag the DB row with a deepeval run and the expected answer.
    run_id: Optional[str] = None
    expected_output: Optional[str] = None
    source: str = "api"


class AskResponse(BaseModel):
    id: Optional[int] = None
    question: str
    answer: str
    contexts: List[str]
    latency_ms: float


def _record(req: "AskRequest", question: str, answer: Optional[str], contexts: List[str],
            latency_ms: float, error: Optional[str] = None) -> Optional[int]:
    global _db_ready
    if db is None:
        return None
    if not _db_ready:
        db.init_db()
        _db_ready = True
    return db.record_answer(
        question, answer, contexts, latency_ms, req.source,
        model=getattr(rag, "MODEL", None) or "unknown",
        embedding_model=getattr(rag, "EMBED_MODEL", None),
        top_k=getattr(rag, "TOP_K", None),
        run_id=req.run_id, expected_output=req.expected_output, error=error,
    )


@router.post("/api/ask", response_model=AskResponse)
@router.post("/ask", response_model=AskResponse, include_in_schema=False)
def ask(req: AskRequest) -> AskResponse:
    question = req.question.strip()
    if not question:
        raise HTTPException(status_code=422, detail="question must not be empty")
    start = time.perf_counter()
    try:
        result = rag.ask(question)
    except Exception as exc:  # surface LLM/API-key errors as 502, and log the failure
        latency_ms = round((time.perf_counter() - start) * 1000, 1)
        _record(req, question, None, [], latency_ms, error=f"{type(exc).__name__}: {exc}")
        if "RESOURCE_EXHAUSTED" in str(exc):  # Gemini 429
            raise HTTPException(
                status_code=429,
                detail="The free Gemini quota is used up for now. Please try again later.",
            ) from exc
        raise HTTPException(status_code=502, detail=f"RAG pipeline failed: {exc}") from exc
    latency_ms = round((time.perf_counter() - start) * 1000, 1)
    answer = result["answer"]
    contexts = list(result.get("contexts", []))
    row_id = _record(req, question, answer, contexts, latency_ms)
    return AskResponse(id=row_id, question=question, answer=answer,
                       contexts=contexts, latency_ms=latency_ms)
