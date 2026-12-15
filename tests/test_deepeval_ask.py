"""deepeval tests that call the running app's /api/ask endpoint.

Run the app first:   uvicorn app:app --port 8000
Then:                deepeval test run tests/test_deepeval_ask.py
(or plain pytest:    pytest tests/test_deepeval_ask.py)

Env vars:
  RAG_API_URL      default http://localhost:8000/api/ask
  RUN_ID           tag stored on each DB row (default deepeval-<timestamp>)
  GOOGLE_API_KEY   needed by deepeval's judge (Gemini by default, see judge.py;
                   JUDGE_PROVIDER=openai + OPENAI_API_KEY to use OpenAI instead)
"""
import json
import os
import sys
import time
from pathlib import Path

import pytest
import requests
from deepeval import assert_test
from deepeval.metrics import (
    AnswerRelevancyMetric,
    ContextualPrecisionMetric,
    ContextualRecallMetric,
    ContextualRelevancyMetric,
    FaithfulnessMetric,
)
from deepeval.test_case import LLMTestCase

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from judge import JUDGE  # noqa: E402

API_URL = os.getenv("RAG_API_URL", "http://localhost:8000/api/ask")
CASES_FILE = Path(__file__).resolve().parent.parent / "testcases" / "testcase_movie.json"
RUN_ID = os.getenv("RUN_ID") or time.strftime("deepeval-%Y%m%d-%H%M%S")
CASES = json.loads(CASES_FILE.read_text(encoding="utf-8"))


def call_app(question: str, expected_output: str | None = None) -> dict:
    payload = {"question": question, "run_id": RUN_ID, "source": "deepeval",
               "expected_output": expected_output}
    resp = requests.post(API_URL, json=payload, timeout=60)
    resp.raise_for_status()
    return resp.json()


@pytest.mark.parametrize("case", CASES, ids=[c["input"] for c in CASES])
def test_movie_rag(case):
    out = call_app(case["input"], case["expected_output"])
    test_case = LLMTestCase(
        input=case["input"],
        actual_output=out["answer"],
        expected_output=case["expected_output"],
        retrieval_context=out["contexts"],
        completion_time=out.get("latency_ms", 0) / 1000,
        metadata={"record_id": out.get("id")},
    )
    metrics = [
        AnswerRelevancyMetric(threshold=0.7, model=JUDGE),
        FaithfulnessMetric(threshold=0.7, model=JUDGE),
        ContextualPrecisionMetric(threshold=0.7, model=JUDGE),
        ContextualRecallMetric(threshold=0.7, model=JUDGE),
        ContextualRelevancyMetric(threshold=0.5, model=JUDGE),
    ]
    assert_test(test_case, metrics)
