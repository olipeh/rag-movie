"""Web server: the Q&A page plus the ask endpoint.

Run:  uvicorn app:app --reload        then open http://127.0.0.1:8000
"""
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

import rag

BASE_DIR = Path(__file__).resolve().parent
app = FastAPI(title="RAG Movie Q&A")


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(BASE_DIR / "static" / "index.html")


try:
    # api.py (endpoint thread) owns POST /api/ask and POST /ask, with DB logging.
    from api import router as api_router

    app.include_router(api_router)
except ImportError:
    # Fallback until api.py exists: same request/response core shape.
    class AskRequest(BaseModel):
        question: str

    @app.post("/api/ask")
    def ask_endpoint(req: AskRequest):
        try:
            result = rag.ask(req.question)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        return {"question": req.question, **result}
