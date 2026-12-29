"""RAG pipeline over data/movies_wikipedia.txt (LangChain + FAISS + Gemini or OpenAI).

Public API (used by the web page, the /ask endpoint and the deepeval scripts):
    ask(question) -> {"answer": str, "contexts": [str]}
    answer_question = ask   # alias
    retrieve(question) -> [str]

Settings (environment variables):
    LLM_PROVIDER        "gemini" (default, has a free tier) or "openai"

  Gemini (LLM_PROVIDER=gemini):
    GOOGLE_API_KEY      (or GEMINI_API_KEY) from https://aistudio.google.com/apikey
    GEMINI_MODEL        chat model, default "gemini-3.5-flash-lite" (free tier)
    GEMINI_EMBED_MODEL  embedding model, default "gemini-embedding-001" (free tier)

  OpenAI (LLM_PROVIDER=openai):
    OPENAI_API_KEY      required
    OPENAI_MODEL        chat model, default "gpt-5-mini"
    OPENAI_EMBED_MODEL  embedding model, default "text-embedding-3-small"

  Common:
    RAG_TOP_K           chunks retrieved per question, default 4
    RAG_FAKE_LLM=1      offline mode: fake embeddings and an answer that just
                        echoes the best-matching chunk. No API key, no cost.
"""
from __future__ import annotations

import os
import threading
from pathlib import Path

from langchain_community.document_loaders import TextLoader
from langchain_community.vectorstores import FAISS
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_text_splitters import CharacterTextSplitter

BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "data" / "movies_wikipedia.txt"

FAKE = os.getenv("RAG_FAKE_LLM", "").lower() in ("1", "true", "yes")
PROVIDER = os.getenv("LLM_PROVIDER", "gemini").strip().lower()
if PROVIDER not in ("gemini", "openai"):
    raise ValueError(f"LLM_PROVIDER must be 'gemini' or 'openai', got {PROVIDER!r}")
if PROVIDER == "gemini":
    MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
    EMBED_MODEL = os.getenv("GEMINI_EMBED_MODEL", "gemini-embedding-001")
else:
    MODEL = os.getenv("OPENAI_MODEL", "gpt-5-mini")
    EMBED_MODEL = os.getenv("OPENAI_EMBED_MODEL", "text-embedding-3-small")
if FAKE:
    MODEL, EMBED_MODEL = "fake-echo", "fake-embeddings"
TOP_K = int(os.getenv("RAG_TOP_K", "4"))

PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You answer questions about movies using only the context below. "
            "If the answer is not in the context, say you don't know or give insightful information related to question .\n\n"
            "Context:\n{context}",
        ),
        ("human", "{question}"),
    ]
)

_lock = threading.Lock()
_retriever = None
_chain = None


def _build():
    """Build the vector store and chain once, on first use."""
    global _retriever, _chain
    with _lock:
        if _retriever is not None:
            return
        documents = TextLoader(str(DATA_FILE), encoding="utf-8").load()
        # Paragraph-aware split; each movie paragraph becomes its own chunk.
        splitter = CharacterTextSplitter(separator="\n\n", chunk_size=500, chunk_overlap=100)
        chunks = splitter.split_documents(documents)

        if FAKE:
            from langchain_community.embeddings import FakeEmbeddings
            from langchain_core.runnables import RunnableLambda

            embedding = FakeEmbeddings(size=256)
            # Echo the first retrieved chunk so tests get a deterministic answer.
            llm = RunnableLambda(lambda prompt_value: prompt_value.to_messages()[0]
                                 .content.split("Context:\n", 1)[-1].split("\n\n")[0])
            parser = RunnableLambda(lambda x: x)
        elif PROVIDER == "gemini":
            from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

            api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
            if not api_key:
                raise RuntimeError("Set GOOGLE_API_KEY (or GEMINI_API_KEY), or use RAG_FAKE_LLM=1")
            embedding = GoogleGenerativeAIEmbeddings(model=EMBED_MODEL, google_api_key=api_key)
            llm = ChatGoogleGenerativeAI(model=MODEL, google_api_key=api_key)
            parser = StrOutputParser()
        else:
            from langchain_openai import ChatOpenAI, OpenAIEmbeddings

            embedding = OpenAIEmbeddings(model=EMBED_MODEL)
            llm = ChatOpenAI(model=MODEL)
            parser = StrOutputParser()

        vectorstore = FAISS.from_documents(chunks, embedding)
        _chain = PROMPT | llm | parser
        _retriever = vectorstore.as_retriever(search_kwargs={"k": TOP_K})


def retrieve(question: str) -> list[str]:
    _build()
    return [d.page_content for d in _retriever.invoke(question)]


def ask(question: str) -> dict:
    """Answer a movie question. Returns {"answer": str, "contexts": [str]}."""
    question = (question or "").strip()
    if not question:
        raise ValueError("question must not be empty")
    contexts = retrieve(question)
    answer = _chain.invoke({"context": "\n\n".join(contexts), "question": question})
    return {"answer": answer, "contexts": contexts}


answer_question = ask


if __name__ == "__main__":
    import sys

    q = " ".join(sys.argv[1:]) or "Who directed the movie Inception?"
    r = ask(q)
    print(f"[{PROVIDER} / {MODEL}]")
    print("Q:", q)
    print("A:", r["answer"])
