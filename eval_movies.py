"""Fixed version of movies.py: runs the 3 sample questions through rag.py and
scores them with deepeval.

Fixes vs movies.py: `RagData` -> deepeval's LLMTestCase; contexts go in
`retrieval_context` (what FaithfulnessMetric reads); evaluate() is called once
with a list of test cases (it runs immediately, there is no .evaluate()).

Run:  python eval_movies.py
      (Gemini by default: needs GOOGLE_API_KEY; see rag.py and judge.py for settings)
"""
from deepeval import evaluate
from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric
from deepeval.test_case import LLMTestCase

import rag
from judge import JUDGE

SAMPLES = [
    ("Who directed the movie Inception?", "Christopher Nolan"),
    ("What is the plot of The Matrix?",
     "The Matrix is about a dystopian future where humans are trapped in a simulated reality."),
    ("When was Titanic released?", "1997"),
]


def build_test_cases():
    cases = []
    for question, expected in SAMPLES:
        result = rag.ask(question)
        print(f"Q: {question}\nA: {result['answer']}\n")
        cases.append(
            LLMTestCase(
                input=question,
                actual_output=result["answer"],
                expected_output=expected,
                retrieval_context=result["contexts"],
            )
        )
    return cases


if __name__ == "__main__":
    evaluate(
        test_cases=build_test_cases(),
        metrics=[AnswerRelevancyMetric(model=JUDGE), FaithfulnessMetric(model=JUDGE)],
    )
    print("\nEvaluation complete.")
