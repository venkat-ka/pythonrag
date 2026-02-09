from fastapi import FastAPI
from pydantic import BaseModel

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

from groq import Groq
import os

app = FastAPI()

# ========== Load Vector DB ==========

embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

db = Chroma(
    persist_directory="./vectordb",
    embedding_function=embeddings
)

# ========== LLM Client ==========

# Set your Groq API key in environment variable:
# setx GROQ_API_KEY "your_key_here"

client = Groq()

# ========== API Models ==========

class QuestionRequest(BaseModel):
    question: str

# ========== Routes ==========

@app.get("/")
def root():
    return {"message": "Python RAG AI Service is running"}

@app.post("/ask")
def ask_question(req: QuestionRequest):

    # 1. Search vector DB RETRIEVAL Part (R of RAG)
    docs = db.similarity_search(req.question, k=3)

    # 2. Build context AUGMENTATION (Injecting Context)
    context = "\n\n".join([d.page_content for d in docs])

    # 3. Build prompt
    prompt = f"""
You are an assistant. Answer ONLY from the context below.
If the answer is not in the context, say "I don't know based on the provided document".

Context:
{context}

Question:
{req.question}
"""

    # 4. Call LLM GENERATION (G of RAG)
    completion = client.chat.completions.create(
    model="llama-3.1-8b-instant",
    messages=[{"role": "user", "content": prompt}],
    temperature=0.2
)


    answer = completion.choices[0].message.content

    return {
        "question": req.question,
        "answer": answer
    }
