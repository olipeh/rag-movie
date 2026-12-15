from langchain.document_loaders import TextLoader
from langchain.vectorstores import FAISS
from langchain.embeddings import OpenAIEmbeddings
from langchain.text_splitter import CharacterTextSplitter
import os

# Step 1: Data Ingestion and Vector Store Setup
# Load documents (Wikipedia text file about movies)
loader = TextLoader("data/movies_wikipedia.txt")
documents = loader.load()

# Split text into chunks
text_splitter = CharacterTextSplitter(chunk_size=500, chunk_overlap=100)
texts = text_splitter.split_documents(documents)

# Create embeddings and vector store
embedding = OpenAIEmbeddings()
vectorstore = FAISS.from_documents(texts, embedding)

# Step 2: Define Retriever and QA Chain
from langchain.chains import RetrievalQA
from langchain.chat_models import ChatOpenAI

llm = ChatOpenAI(model_name="gpt-3.5-turbo")
retriever = vectorstore.as_retriever(search_kwargs={"k": 4})
qa_chain = RetrievalQA.from_chain_type(llm=llm, retriever=retriever)

# Step 3: Example QA
query = "Who directed the movie Inception?"
result = qa_chain.run(query)
print("Q:", query)
print("A:", result)

# Step 4: Prepare Dataset for Deepeval
from deepeval.dataset import EvaluationDataset
from deepeval.test_case import LLMTestCase

# Manually prepare some evaluation examples (or load from JSON)


data = LLMTestCase(
        input="Who directed the movie Inception?",
        actual_output=result,
        expected_output="Christopher Nolan",
        contexts=[doc.page_content for doc in retriever.get_relevant_documents("Inception")]
    )

dataset = EvaluationDataset(test_cases=
[
    RagData(
        input="Who directed the movie Inception?",
        actual_output=result,
        expected_output="Christopher Nolan",
        contexts=[doc.page_content for doc in retriever.get_relevant_documents("Inception")]
    ),
    RagData(
        input="What is the plot of The Matrix?",
        actual_output=qa_chain.run("What is the plot of The Matrix?"),
        expected_output="The Matrix is about a dystopian future where humans are trapped in a simulated reality.",
        contexts=[doc.page_content for doc in retriever.get_relevant_documents("The Matrix")]
    ),
    RagData(
        input="When was Titanic released?",
        actual_output=qa_chain.run("When was Titanic released?"),
        expected_output="1997",
        contexts=[doc.page_content for doc in retriever.get_relevant_documents("Titanic")]
    )
]

                            )
# Step 5: Evaluate with Deepeval
from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric
from deepeval import evaluate

metrics = [AnswerRelevancyMetric(), FaithfulnessMetric()]
evaluator = evaluate(test_cases=dataset, metrics=metrics)
evaluator.evaluate()

# Save or print report (optional)
print("\nEvaluation complete.")
