"""Which LLM deepeval uses as its judge (the model that scores the answers).

    from judge import JUDGE
    AnswerRelevancyMetric(model=JUDGE)

Settings (environment variables):
    JUDGE_PROVIDER  "gemini" or "openai"; defaults to LLM_PROVIDER, else "gemini"
    JUDGE_MODEL     default "gemini-3.8-flash" (free tier, one step bigger than the
                    app's flash-lite); for OpenAI, unset means deepeval's default
    GOOGLE_API_KEY  (or GEMINI_API_KEY) for Gemini; OPENAI_API_KEY for OpenAI

A judge a bit stronger than the app model gives steadier scores.
"""
import os

JUDGE_PROVIDER = (os.getenv("JUDGE_PROVIDER") or os.getenv("LLM_PROVIDER") or "gemini").strip().lower()


def get_judge():
    if JUDGE_PROVIDER == "gemini":
        from deepeval.models import GeminiModel

        api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError("deepeval judge: set GOOGLE_API_KEY (or GEMINI_API_KEY)")
        return GeminiModel(model=os.getenv("JUDGE_MODEL", "gemini-3.8-flash"), api_key=api_key)
    if JUDGE_PROVIDER == "openai":
        # deepeval metrics accept an OpenAI model name as a string; None = deepeval default.
        return os.getenv("JUDGE_MODEL") or None
    raise ValueError(f"JUDGE_PROVIDER must be 'gemini' or 'openai', got {JUDGE_PROVIDER!r}")


JUDGE = get_judge()
